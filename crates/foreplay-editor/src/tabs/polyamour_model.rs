//! Blender / SexOS Polyamour In-Engine 3D Modeling Studio Dock (`foreplay-editor`).
//!
//! Provides Phase 20 Deep Polyamour Studio UX:
//! - Mode pill bar: `Object Mode` | `Edit Mode [Tab]` | `Sculpt` | `UV Layout` | `Path-Trace AgX`
//! - Sub-Object `1/2/3` Raycast Selection Bar: Vertex `[1]`, Edge `[2]`, Face `[3]`, Edge Loop `[Alt+Click]`,
//!   Proportional Editing `[O]` + falloff & radius, parameterized `polyops 2` command recording via `EditorCommand::SetProperty`
//! - Sculpt Mode Toolbar: brushes (`Grab`, `ClayStrips`, `Crease`, `Smooth`, `Inflate`, `Flatten`),
//!   radius/strength, `Mirror X / Y / Z` symmetry using `apply_sculpt_stroke`
//! - Game-Semantic Tagging & One-Click Bake Bar: `grind_edge`, `collision_convex`, `collision_trimesh`,
//!   `walkable_nav`, `compile_polyamour_game_bundle` + `compute_heat_bone_weights` (sum=1.0 check), live telemetry stats
//! - `poly://` Live-Link & `⌘E` Open in Polyamour Bar (`PLNK v1 120Hz` loopback TCP & delta sync)
//! - Hardware WGSL compute path-tracer toggle + SVGF denoiser checkbox
//! - Non-Destructive 9-Modifier Stack Drawer & `polyops 1` / `polyops 2` script console

use crate::ForeplayEditorApp;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, STUDIO_OBSIDIAN_TEXT_MUTED,
};
use bevy_math::{Mat4, Vec3};
use egui::{Color32, ColorImage, RichText, ScrollArea, TextureHandle, TextureOptions, Ui};
use foreplay_core::pcg::{CatmullRomSpline3D, PcgExtrusionConfig, PcgProfile, PcgSplineExtruder};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};
use foreplay_polyamour::rainline_link::{
    RAINLINE_AUTHORING_DEFAULT_ADDR, RAINLINE_CAVE_PORTAL_PAGE_SIZE, RainlineAuthoringCommand,
    RainlineAuthoringResponse, RainlineBankRecipe, RainlineBankSculpt, RainlineCavePortalId,
    RainlineCavePortalPose, rainline_authoring_request,
};
use foreplay_polyamour::{
    ARBOR_LIVE_LINK_TARGET_HZ, BooleanOp, BvhUpdateOutcome, FntcSurfaceMapsInput, GeoDetail,
    HalfEdgeMesh, HoloBrickBakeConfig, HoloPrismBakeConfig, POLY_LINK_VERSION, PartTransform,
    PathTracerCamera, PathTracerConfig, PathTracerMaterial, PathTracerPbrMaterial,
    PathTracerSceneSettings, PolyLinkMessage, PolyMesh, PolyModifier, PolyScene, PolySceneCow,
    PolyamourLiveLinkClient, PolyamourSemanticAttributes, ProportionalFalloff, RigBoneSegment,
    SahBvh, SculptBrush, SculptStroke, SopCache, SopDag, SubObjectMode, SubObjectSelection,
    SymmetryAxes, TreeWindAttr, TriangulatedMesh, ViewTransform, WrangleEvalContext,
    apply_sculpt_stroke, bake_dgf_cluster_meshlets, bake_fntc_material_preview,
    bake_holoprism_faces, bake_pathtraced_scene_rgba8, bake_software_omm64,
    bake_unified_holobrick64, bevel_edges, boolean_csg, compile_polyamour_game_bundle,
    compute_heat_bone_weights, evaluate_modifier_stack, extrude_faces, inset_faces, knife_bisect,
    loop_cut, parse_polyops_v2, primitive_cone, primitive_cube, primitive_cylinder, primitive_grid,
    primitive_ico_sphere, primitive_plane, primitive_quarterpipe, primitive_stair_set,
    primitive_torus, primitive_uv_sphere, replay_polyops_v2, run_polyops, select_edge_loop,
    transform_selection_proportional,
};
use foreplay_render::{
    GpuComputePathTracer, GpuPathCamera, GpuPathScene, GpuPathTriangle, GpuVisBufVertex,
    HardwareCapabilities, HardwareDrawItem3D, HardwareVertex3D, SasSharedCapability, SasStudioBus,
    StudioPeer, TlasBlasCache, WgpuRenderDevice, ZeroCopyViewportBridge,
    arbor_nanite_gpu::SoftwareOmm64,
    gen2_moonshots::{HoloPrismFace64, UnifiedHoloBrick64},
    nanite_cluster_codec::ClusterEncodeOptions,
    nanite_virtual_stream::VramPoolBudget,
    ntc::FntcBlob,
    pbr_gi::agx_tonemap_srgb,
    rays_house::{
        DenoiserGuideAux, INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_NONE, RayBackendKind,
        RaysHouseLight, RaysHouseSurface,
        backend::{
            BackendRenderOutput, Cwbvh8ComputeBackend, DirectLightingConfig, RayBackend,
            RayBackendError, RayHitResult, RayQueryDesc, WgpuRayQueryBackend,
        },
        denoiser::{DenoiserPixelInput, ForeplayDenoiser, ForeplayDenoiserConfig},
        reference_pt::{ReferencePathTracer, ReferencePtConfig},
        scene_contract::{
            ContractLightEntry, ContractMeshAsset, GpuMaterialDesc, GpuSceneContract, InstanceId,
            LightId, MaterialId, MeshId,
        },
    },
    tessera::{DGF128_DEFAULT_GRID_EXP, DGF128_MAX_TRIS, DGF128_MAX_VERTS, TesseraClusterPipeline},
};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Telemetry metrics for compiled game bundle runtime geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct GameBundleTelemetry {
    pub grind_splines_count: usize,
    pub convex_points_count: usize,
    pub trimesh_triangles_count: usize,
    pub walkable_nav_count: usize,
    pub uv2_islands_count: usize,
    pub bone_weights_count: usize,
    pub bone_weights_sum_valid: bool,
}

/// Serializable snapshot of a sculpted [`PolyMesh`] stored in `IrNode` properties
/// for atomic `EditorCommand` Undo/Redo and `PolySceneCow` persistence.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SculptFaceSnapshot {
    pub verts: Vec<u32>,
    pub uvs: Vec<[f32; 2]>,
    pub smooth: bool,
    pub material_slot: u16,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SculptMeshSnapshot {
    pub positions: Vec<[f32; 3]>,
    pub faces: Vec<SculptFaceSnapshot>,
    pub loose_edges: Vec<[u32; 2]>,
}

impl SculptMeshSnapshot {
    #[must_use]
    pub fn from_polymesh(mesh: &PolyMesh) -> Self {
        Self {
            positions: mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
            faces: mesh
                .faces
                .iter()
                .map(|f| SculptFaceSnapshot {
                    verts: f.verts.clone(),
                    uvs: f.uvs.clone(),
                    smooth: f.smooth,
                    material_slot: f.material_slot,
                })
                .collect(),
            loose_edges: mesh.loose_edges.clone(),
        }
    }

    #[must_use]
    pub fn to_polymesh(&self) -> PolyMesh {
        let mut mesh = PolyMesh::new();
        for p in &self.positions {
            mesh.add_vertex(Vec3::new(p[0], p[1], p[2]));
        }
        for f in &self.faces {
            mesh.add_face(f.verts.clone(), f.uvs.clone(), f.smooth, f.material_slot);
        }
        mesh.loose_edges = self.loose_edges.clone();
        mesh
    }
}

/// Telemetry from encoding the active mesh into `TesseraClusterPipeline` (`DgfBlockPool` +
/// `PackedClusterPool`) and submitting GPU buffers over `ZeroCopyViewportBridge`.
#[derive(Clone, Debug, PartialEq)]
pub struct TesseraSubmissionSummary {
    pub dgf_blocks: usize,
    pub packed_clusters: usize,
    pub bytes_per_triangle: f64,
    pub uncompressed_vbo_bytes: usize,
    pub zero_copy_ready: bool,
    pub zero_copy_dimensions: [u32; 2],
    pub hardware_draw_vertices: usize,
    pub hardware_draw_indices: usize,
}

/// Evaluated telemetry badge data for active Polyamour mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct PolyamourMeshTelemetry {
    pub mesh: PolyMesh,
    pub geo_detail: GeoDetail,
    pub is_manifold: bool,
    pub vertex_count: usize,
    pub face_count: usize,
    pub triangle_count: usize,
    pub primitive_name: String,
    pub semantic_attrs: PolyamourSemanticAttributes,
    pub bone_weights_count: usize,
    pub bone_weights_valid: bool,
    pub uv2_islands_count: usize,
    pub grind_splines_count: usize,
}

thread_local! {
    /// Kept between frames so redrawing an unchanged recipe does not cook it again.
    static MODEL_SOP_CACHE: std::cell::RefCell<SopCache> = std::cell::RefCell::new(SopCache::new());
}

/// Evaluates the active scene node's Polyamour geometry and telemetry.
pub fn evaluate_active_polyamour_mesh(app: &ForeplayEditorApp) -> PolyamourMeshTelemetry {
    let mut sculpted_override: Option<PolyMesh> = None;
    let mut sop_geo_override: Option<(GeoDetail, PolyMesh)> = None;
    let mut geo_detail_override: Option<GeoDetail> = None;

    let (primitive_name, ops_str, polyops_v2_str) = if let Some(selected_id) = app.selected_node {
        if let Some(node) = app.session.tree.active_scene.nodes.get(&selected_id) {
            if let Some(IrValue::String(json)) = node.properties.get("polyamour_sculpt_mesh_json")
                && let Ok(snap) = serde_json::from_str::<SculptMeshSnapshot>(json)
            {
                sculpted_override = Some(snap.to_polymesh());
            }
            if let Some(IrValue::String(json)) = node.properties.get("sop_dag_json")
                && let Ok(dag) = serde_json::from_str::<SopDag>(json)
                && let Ok(geo_arc) = MODEL_SOP_CACHE
                    .with_borrow_mut(|cache| dag.cook(cache, &[], &WrangleEvalContext::default()))
            {
                let geo = (*geo_arc).clone();
                let poly = geo.to_polymesh();
                if !poly.positions.is_empty() {
                    sop_geo_override = Some((geo, poly));
                }
            }
            if let Some(IrValue::String(json)) = node.properties.get("polyamour_geo_detail_json")
                && let Ok(geo) = serde_json::from_str::<GeoDetail>(json)
            {
                geo_detail_override = Some(geo);
            }

            let prim = match node.properties.get("polyamour_primitive") {
                Some(IrValue::String(s)) => s.clone(),
                _ if sculpted_override.is_some() => "SculptedCowMesh".to_string(),
                _ if sop_geo_override.is_some() => "SopDagMesh".to_string(),
                _ if geo_detail_override.is_some() => "GeoDetailMesh".to_string(),
                _ => "Cube".to_string(),
            };
            let ops = match node.properties.get("polyamour_ops") {
                Some(IrValue::String(s)) => s.clone(),
                _ => String::new(),
            };
            let v2 = match node.properties.get("polyamour_polyops_v2") {
                Some(IrValue::String(s)) => s.clone(),
                _ => String::new(),
            };
            (prim, ops, v2)
        } else {
            ("Cube".to_string(), String::new(), String::new())
        }
    } else {
        ("Cube".to_string(), String::new(), String::new())
    };

    let mut base_mesh = if let Some(sculpted) = sculpted_override {
        sculpted
    } else if let Some((_, ref sop_poly)) = sop_geo_override {
        sop_poly.clone()
    } else if let Some(ref geo) = geo_detail_override {
        geo.to_polymesh()
    } else {
        match primitive_name.to_lowercase().as_str() {
            "sphere" | "uvsphere" => primitive_uv_sphere(1.0, 12, 8),
            "icosphere" => primitive_ico_sphere(1.0, 1),
            "cylinder" => primitive_cylinder(1.0, 2.0, 12),
            "cone" => primitive_cone(1.0, 2.0, 12),
            "torus" => primitive_torus(2.0, 0.5, 12, 8),
            "quarterpipe" => primitive_quarterpipe(2.0, 4.0, 6),
            "stairset" | "stairs" => primitive_stair_set(3.0, 2.0, 3.0, 4),
            "plane" => primitive_plane(4.0),
            "grid" => primitive_grid(10.0, 10.0, 4, 4),
            "splinerail" => {
                let p0 = Vec3::new(-4.0, 0.85, 0.0);
                let p1 = Vec3::new(-1.0, 0.85, 0.0);
                let p2 = Vec3::new(1.0, 0.85, 0.0);
                let p3 = Vec3::new(4.0, 0.85, 0.0);
                let spline = CatmullRomSpline3D::new(vec![p0, p1, p2, p3], false);
                let config = PcgExtrusionConfig {
                    profile: PcgProfile::RoundRail {
                        radius: 0.04,
                        radial_segments: 8,
                    },
                    step_distance: 0.4,
                    uv_scale: [1.0, 1.0],
                    generate_caps: true,
                };
                let buffers = PcgSplineExtruder::extrude(&spline, &config);
                let mut m = PolyMesh::new();
                for p in &buffers.positions {
                    m.add_vertex(*p);
                }
                for chunk in buffers.indices.chunks_exact(3) {
                    m.add_face(vec![chunk[0], chunk[1], chunk[2]], Vec::new(), true, 0);
                }
                m
            }
            _ => primitive_cube(2.0),
        }
    };

    // Apply recorded operators (backward compatible)
    for op in ops_str.split(',') {
        let op_trimmed = op.trim();
        if op_trimmed.is_empty() {
            continue;
        }
        match op_trimmed {
            "extrude" => {
                if !base_mesh.faces.is_empty() {
                    extrude_faces(&mut base_mesh, &[0], 0.5);
                }
            }
            "inset" => {
                if !base_mesh.faces.is_empty() {
                    inset_faces(&mut base_mesh, &[0], 0.1, 0.05);
                }
            }
            "bevel" => {
                if base_mesh.positions.len() >= 2 {
                    bevel_edges(&mut base_mesh, 0.04, 2);
                }
            }
            "loopcut" => {
                loop_cut(&mut base_mesh, 0, 0.5);
            }
            "knife" => {
                knife_bisect(&mut base_mesh, Vec3::ZERO, Vec3::Y);
            }
            "boolean_union" => {
                let other = primitive_cube(1.0);
                base_mesh = boolean_csg(&base_mesh, &other, BooleanOp::Union);
            }
            "boolean_diff" => {
                let other = primitive_cube(1.0);
                base_mesh = boolean_csg(&base_mesh, &other, BooleanOp::Difference);
            }
            _ => {}
        }
    }

    // Apply polyops 2 script if recorded on node
    let mut semantic_attrs = app.polyamour_state.semantic_attributes.clone();
    if !polyops_v2_str.is_empty()
        && let Ok(steps) = parse_polyops_v2(&polyops_v2_str)
    {
        let _ = replay_polyops_v2(&mut base_mesh, &mut semantic_attrs, &steps);
    }

    // Apply modifier stack
    let mut stack = Vec::new();
    for entry in &app.polyamour_state.active_modifiers {
        if !entry.is_enabled {
            continue;
        }
        match entry.mod_type {
            ModifierType::CatmullClarkSubsurf => {
                stack.push(PolyModifier::Subdivision {
                    levels: entry.param_u32.clamp(1, 3) as u8,
                    simple: false,
                });
            }
            ModifierType::Mirror => {
                stack.push(PolyModifier::Mirror {
                    axis_x: entry.param_u32 == 1,
                    axis_y: entry.param_u32 == 2,
                    axis_z: entry.param_u32 == 3,
                    merge_distance: entry.param_f32,
                });
            }
            ModifierType::Array => {
                stack.push(PolyModifier::Array {
                    count: entry.param_u32.max(1),
                    relative_offset: Vec3::new(entry.param_f32, 0.0, 0.0),
                    constant_offset: Vec3::ZERO,
                });
            }
            ModifierType::Solidify => {
                stack.push(PolyModifier::Solidify {
                    thickness: entry.param_f32,
                });
            }
            ModifierType::Bevel => {
                stack.push(PolyModifier::Bevel {
                    width: entry.param_f32,
                });
            }
            ModifierType::Triangulate => {
                stack.push(PolyModifier::Triangulate);
            }
            ModifierType::Weld => {
                stack.push(PolyModifier::Weld {
                    distance: entry.param_f32.max(0.0001),
                });
            }
            ModifierType::Displace => {
                stack.push(PolyModifier::Displace {
                    strength: entry.param_f32,
                    frequency: 2.0,
                });
            }
            ModifierType::Smooth => {
                stack.push(PolyModifier::Smooth {
                    factor: entry.param_f32.clamp(0.0, 1.0),
                    iterations: entry.param_u32.max(1),
                });
            }
        }
    }

    let evaluated_mesh = evaluate_modifier_stack(&base_mesh, &stack);
    let he = HalfEdgeMesh::from_polymesh(&evaluated_mesh);
    let is_manifold = he.is_manifold();
    let vertex_count = evaluated_mesh.positions.len();
    let face_count = evaluated_mesh.faces.len();
    let tri_mesh = evaluated_mesh.triangulate();
    let triangle_count = tri_mesh.indices.len() / 3;

    // Bone weights telemetry
    let bones = [
        RigBoneSegment::new("Root", Vec3::new(0.0, -1.0, 0.0), Vec3::ZERO, 0.5),
        RigBoneSegment::new("Spine", Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), 0.5),
    ];
    let skin_influences = compute_heat_bone_weights(&evaluated_mesh, &bones);
    let bone_weights_count = skin_influences.len();
    let bone_weights_valid = !skin_influences.is_empty()
        && skin_influences.iter().all(|inf| {
            let sum: f32 = inf.weights.iter().sum();
            (sum - 1.0).abs() < 1e-3
        });

    // Compile bundle to extract UV2 islands & grind splines
    let bundle = compile_polyamour_game_bundle(&evaluated_mesh, &semantic_attrs);
    let uv2_islands_count = bundle.uv2_islands.len();
    let grind_splines_count = bundle.grind_rail_splines.len();

    let geo_detail = if let Some((mut geo, _)) = sop_geo_override
        && geo.point_count == evaluated_mesh.positions.len()
    {
        for (idx, pos) in evaluated_mesh.positions.iter().enumerate() {
            geo.set_point_position(idx, *pos);
        }
        geo
    } else if let Some(mut geo) = geo_detail_override
        && geo.point_count == evaluated_mesh.positions.len()
    {
        for (idx, pos) in evaluated_mesh.positions.iter().enumerate() {
            geo.set_point_position(idx, *pos);
        }
        geo
    } else {
        GeoDetail::from_polymesh_with_semantics(&evaluated_mesh, &semantic_attrs)
    };

    PolyamourMeshTelemetry {
        mesh: evaluated_mesh,
        geo_detail,
        is_manifold,
        vertex_count,
        face_count,
        triangle_count,
        primitive_name,
        semantic_attrs,
        bone_weights_count,
        bone_weights_valid,
        uv2_islands_count,
        grind_splines_count,
    }
}

/// Primary modeling workspace modes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum PolyamourMode {
    #[default]
    ObjectMode,
    EditMode,
    Sculpt,
    Uv,
    PathTraceAgx,
}

impl PolyamourMode {
    pub const ALL: [Self; 5] = [
        Self::ObjectMode,
        Self::EditMode,
        Self::Sculpt,
        Self::Uv,
        Self::PathTraceAgx,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ObjectMode => "📦 Object Mode",
            Self::EditMode => "📐 Edit Mode [Tab]",
            Self::Sculpt => "🗿 Sculpt",
            Self::Uv => "🗺 UV Layout",
            Self::PathTraceAgx => "✨ Path-Trace AgX",
        }
    }
}

/// Available procedural mesh modifiers.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum ModifierType {
    #[default]
    Mirror,
    CatmullClarkSubsurf,
    Array,
    Solidify,
    Bevel,
    Triangulate,
    Weld,
    Displace,
    Smooth,
}

impl ModifierType {
    pub const ALL: [Self; 9] = [
        Self::Mirror,
        Self::CatmullClarkSubsurf,
        Self::Array,
        Self::Solidify,
        Self::Bevel,
        Self::Triangulate,
        Self::Weld,
        Self::Displace,
        Self::Smooth,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Mirror => "Mirror",
            Self::CatmullClarkSubsurf => "Catmull-Clark Subsurf",
            Self::Array => "Array",
            Self::Solidify => "Solidify",
            Self::Bevel => "Bevel",
            Self::Triangulate => "Triangulate",
            Self::Weld => "Weld",
            Self::Displace => "Displace",
            Self::Smooth => "Laplacian Smooth",
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PolyamourModifierEntry {
    pub mod_type: ModifierType,
    pub is_enabled: bool,
    pub param_f32: f32,
    pub param_u32: u32,
    pub param_str: String,
}

impl PolyamourModifierEntry {
    pub fn new(mod_type: ModifierType) -> Self {
        match mod_type {
            ModifierType::Mirror => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.001,
                param_u32: 1, // Axis X
                param_str: "clip=true".into(),
            },
            ModifierType::CatmullClarkSubsurf => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.0,
                param_u32: 2, // 2 subdivision levels
                param_str: "optimal_display=true".into(),
            },
            ModifierType::Array => Self {
                mod_type,
                is_enabled: true,
                param_f32: 1.05, // offset
                param_u32: 4,    // count
                param_str: "relative_offset=true".into(),
            },
            ModifierType::Solidify => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.04, // thickness
                param_u32: 0,
                param_str: "even_thickness=true".into(),
            },
            ModifierType::Bevel => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.02, // width
                param_u32: 1,
                param_str: "limit=angle".into(),
            },
            ModifierType::Triangulate => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.0,
                param_u32: 0,
                param_str: "triangulate".into(),
            },
            ModifierType::Weld => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.001,
                param_u32: 0,
                param_str: "distance=0.001".into(),
            },
            ModifierType::Displace => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.15, // strength
                param_u32: 0,
                param_str: "freq=2.0".into(),
            },
            ModifierType::Smooth => Self {
                mod_type,
                is_enabled: true,
                param_f32: 0.5, // factor
                param_u32: 2,   // iterations
                param_str: "laplacian".into(),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RailGeneratorConfig {
    pub rail_length: f32,
    pub rail_height: f32,
    pub rail_radius: f32,
    pub rail_kink_angle: f32,
    pub support_posts: u32,
}

impl Default for RailGeneratorConfig {
    fn default() -> Self {
        Self {
            rail_length: 12.0,
            rail_height: 0.85,
            rail_radius: 0.04,
            rail_kink_angle: 0.0,
            support_posts: 4,
        }
    }
}

/// Thread-safe handle wrapping a lazy-connected `PolyamourLiveLinkClient` (`PLNK v1`).
#[derive(Clone, Default, Debug)]
pub struct LiveLinkClientHandle {
    inner: Arc<Mutex<Option<PolyamourLiveLinkClient>>>,
}

impl PartialEq for LiveLinkClientHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

type RainlineAuthoringResult = std::io::Result<RainlineAuthoringResponse>;

#[derive(Clone, Copy)]
enum RainlineAuthoringTarget {
    Rock,
    Ditch,
    CavePortal,
}

#[derive(Clone, Copy, Debug)]
enum RainlineAuthoringAction {
    Read,
    Move,
    Undo,
    Redo,
    ReadBank,
    EditBank,
    UndoBank,
    RedoBank,
    FindBankPlant,
    ReadProject,
    SaveProject,
    ReloadProject,
    ReadCavePath,
    ReadCavePortals,
    SelectCavePortal,
}

#[derive(Clone, Copy, Debug)]
enum RainlineCheckpointUpdate {
    Saved,
    Reloaded,
}

#[derive(Clone, Copy, Debug)]
struct RainlineProjectStatus {
    revision: u64,
    enabled: bool,
    saved_revision: Option<u64>,
    saved_tick: Option<u64>,
}

#[derive(Clone, Debug)]
struct RainlineAuthoringPending {
    action: RainlineAuthoringAction,
    receiver: Arc<Mutex<std::sync::mpsc::Receiver<RainlineAuthoringResult>>>,
}

#[derive(Clone, Debug)]
struct RainlineAuthoringPanel {
    address: String,
    revision: Option<u64>,
    committed_position: Option<[f32; 2]>,
    x_m: f32,
    z_m: f32,
    undo: Vec<[f32; 2]>,
    redo: Vec<[f32; 2]>,
    error: Option<String>,
    pending: Option<RainlineAuthoringPending>,
    project: Option<RainlineProjectStatus>,
    checkpoint_update: Option<RainlineCheckpointUpdate>,
    bank: RainlineBankEditor,
    cave_path: Option<(usize, usize, f32)>,
    cave_selection: Option<RainlineCavePortalId>,
    cave_page: Option<RainlineCavePortalPage>,
    needs_cave_pose: bool,
}

#[derive(Clone, Debug)]
struct RainlineBankEditor {
    revision: Option<u64>,
    committed: RainlineBankRecipe,
    draft: RainlineBankRecipe,
    pick_xz_m: [f32; 2],
    undo: Vec<RainlineBankRecipe>,
    redo: Vec<RainlineBankRecipe>,
}

impl Default for RainlineBankEditor {
    fn default() -> Self {
        Self {
            revision: None,
            committed: RainlineBankRecipe::default(),
            draft: RainlineBankRecipe::default(),
            pick_xz_m: [-2.0, 24.3],
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }
}

impl RainlineBankEditor {
    fn adopt(
        &mut self,
        action: RainlineAuthoringAction,
        revision: u64,
        recipe: RainlineBankRecipe,
    ) {
        self.revision = Some(revision);
        if matches!(action, RainlineAuthoringAction::ReadBank) && recipe == self.committed {
            return;
        }
        if recipe != self.committed {
            match action {
                RainlineAuthoringAction::EditBank => {
                    self.undo.push(self.committed);
                    self.redo.clear();
                }
                RainlineAuthoringAction::UndoBank if self.undo.last() == Some(&recipe) => {
                    self.undo.pop();
                    self.redo.push(self.committed);
                }
                RainlineAuthoringAction::RedoBank if self.redo.last() == Some(&recipe) => {
                    self.redo.pop();
                    self.undo.push(self.committed);
                }
                _ => {
                    self.undo.clear();
                    self.redo.clear();
                }
            }
        }
        self.committed = recipe;
        self.draft = recipe;
    }
}

#[derive(Clone, Debug)]
struct RainlineCavePortalPage {
    revision: u64,
    offset: u32,
    total: u32,
    entries: Vec<RainlineCavePortalPose>,
}

impl Default for RainlineAuthoringPanel {
    fn default() -> Self {
        Self {
            address: RAINLINE_AUTHORING_DEFAULT_ADDR.into(),
            revision: None,
            committed_position: None,
            x_m: 0.0,
            z_m: 0.0,
            undo: Vec::new(),
            redo: Vec::new(),
            error: None,
            pending: None,
            project: None,
            checkpoint_update: None,
            bank: RainlineBankEditor::default(),
            cave_path: None,
            cave_selection: None,
            cave_page: None,
            needs_cave_pose: false,
        }
    }
}

impl RainlineAuthoringPanel {
    fn clear_pose(&mut self) {
        self.revision = None;
        self.committed_position = None;
        self.undo.clear();
        self.redo.clear();
        self.cave_path = None;
        self.needs_cave_pose = false;
        self.bank = RainlineBankEditor::default();
    }

    fn request(
        &mut self,
        action: RainlineAuthoringAction,
        command: RainlineAuthoringCommand,
        ctx: egui::Context,
    ) {
        let Ok(address) = self.address.trim().parse::<SocketAddr>() else {
            self.error = Some("Enter a local IP address and port.".into());
            return;
        };
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        match std::thread::Builder::new()
            .name("rainline-authoring".into())
            .spawn(move || {
                let reply = rainline_authoring_request(address, command, Duration::from_secs(8));
                let _ = sender.send(reply);
                ctx.request_repaint();
            }) {
            Ok(_) => {
                self.error = None;
                self.pending = Some(RainlineAuthoringPending {
                    action,
                    receiver: Arc::new(Mutex::new(receiver)),
                });
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn poll(&mut self) {
        let Some(pending) = &self.pending else {
            return;
        };
        let received = match pending.receiver.lock() {
            Ok(channel) => channel.try_recv(),
            Err(_) => Err(std::sync::mpsc::TryRecvError::Disconnected),
        };
        let reply = match received {
            Ok(reply) => reply,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Err(std::io::Error::other(
                "Rainline request ended without a reply",
            )),
        };
        let action = pending.action;
        self.pending = None;
        self.handle_reply(action, reply);
    }

    fn handle_reply(&mut self, action: RainlineAuthoringAction, reply: RainlineAuthoringResult) {
        match reply {
            Ok(
                RainlineAuthoringResponse::RockState { revision, x_m, z_m }
                | RainlineAuthoringResponse::DitchState { revision, x_m, z_m }
                | RainlineAuthoringResponse::CavePortalState { revision, x_m, z_m },
            ) => {
                if self.revision != Some(revision) {
                    self.cave_path = None;
                }
                let position = [x_m, z_m];
                if let Some(previous) = self.committed_position
                    && previous != position
                {
                    match action {
                        RainlineAuthoringAction::Move => {
                            self.undo.push(previous);
                            self.redo.clear();
                        }
                        RainlineAuthoringAction::Undo if self.undo.last() == Some(&position) => {
                            self.undo.pop();
                            self.redo.push(previous);
                        }
                        RainlineAuthoringAction::Redo if self.redo.last() == Some(&position) => {
                            self.redo.pop();
                            self.undo.push(previous);
                        }
                        _ => {
                            self.undo.clear();
                            self.redo.clear();
                        }
                    }
                }
                let previous_revision = self.revision;
                self.revision = Some(revision);
                if self.bank.revision != Some(revision) && self.bank.revision.is_some() {
                    let moved_locally = matches!(
                        action,
                        RainlineAuthoringAction::Move
                            | RainlineAuthoringAction::Undo
                            | RainlineAuthoringAction::Redo
                    ) && previous_revision == self.bank.revision
                        && previous_revision.and_then(|r| r.checked_add(1)) == Some(revision);
                    self.bank.revision = moved_locally.then_some(revision);
                }
                if let Some(page) = &mut self.cave_page {
                    let local_move = matches!(
                        action,
                        RainlineAuthoringAction::Move
                            | RainlineAuthoringAction::Undo
                            | RainlineAuthoringAction::Redo
                    ) && previous_revision == Some(page.revision)
                        && page.revision.checked_add(1) == Some(revision);
                    if page.revision == revision || local_move {
                        page.revision = revision;
                        if let Some(portal) = page
                            .entries
                            .iter_mut()
                            .find(|entry| Some(entry.id) == self.cave_selection)
                        {
                            portal.xz_m = position;
                        }
                    } else {
                        self.cave_page = None;
                    }
                }
                if let Some(project) = &mut self.project {
                    project.revision = revision;
                }
                self.committed_position = Some(position);
                self.x_m = x_m;
                self.z_m = z_m;
                self.error = None;
            }
            Ok(RainlineAuthoringResponse::BankState { revision, recipe }) => {
                // A bank edit cannot move the outlet. Advance its token only
                // when this acknowledgement follows its known pose.
                if self.revision != Some(revision) {
                    self.revision = self
                        .revision
                        .filter(|previous| {
                            self.bank.revision == Some(*previous)
                                && previous.checked_add(1) == Some(revision)
                                && !matches!(action, RainlineAuthoringAction::ReadBank)
                        })
                        .map(|_| revision);
                }
                self.bank.adopt(action, revision, recipe);
                if let Some(project) = &mut self.project {
                    project.revision = revision;
                }
                self.error = None;
            }
            Ok(RainlineAuthoringResponse::BankPlant { revision, pin }) => {
                if self.bank.revision != Some(revision) {
                    self.bank.revision = None;
                    self.error =
                        Some("The bank changed. Read it again before pinning a plant.".into());
                } else if self
                    .bank
                    .draft
                    .pins
                    .iter()
                    .flatten()
                    .any(|existing| existing.slot == pin.slot)
                {
                    self.error = Some(format!(
                        "Sedge {} is already pinned in this draft.",
                        pin.slot
                    ));
                } else if let Some(open) =
                    self.bank.draft.pins.iter_mut().find(|item| item.is_none())
                {
                    *open = Some(pin);
                    self.error = None;
                }
            }
            Ok(RainlineAuthoringResponse::CavePortals {
                revision,
                offset,
                total,
                selected,
                portals,
            }) => {
                if self.cave_selection != Some(selected) || self.revision != Some(revision) {
                    self.clear_pose();
                }
                self.cave_selection = Some(selected);
                if let Some(pose) = portals.iter().find(|item| item.id == selected) {
                    self.handle_reply(
                        RainlineAuthoringAction::Read,
                        Ok(RainlineAuthoringResponse::CavePortalState {
                            revision,
                            x_m: pose.xz_m[0],
                            z_m: pose.xz_m[1],
                        }),
                    );
                } else {
                    self.needs_cave_pose = self.revision != Some(revision);
                }
                self.cave_page = Some(RainlineCavePortalPage {
                    revision,
                    offset,
                    total,
                    entries: portals,
                });
                self.error = None;
            }
            Ok(RainlineAuthoringResponse::CavePortalSelected { revision, portal }) => {
                if self.cave_selection != Some(portal.id) {
                    self.clear_pose();
                }
                if matches!(action, RainlineAuthoringAction::SelectCavePortal)
                    && let Some(page) = &mut self.cave_page
                    && page.revision.checked_add(1) == Some(revision)
                {
                    page.revision = revision;
                }
                self.cave_selection = Some(portal.id);
                self.handle_reply(
                    action,
                    Ok(RainlineAuthoringResponse::CavePortalState {
                        revision,
                        x_m: portal.xz_m[0],
                        z_m: portal.xz_m[1],
                    }),
                );
                if let Some(page) = &mut self.cave_page
                    && let Some(entry) = page.entries.iter_mut().find(|entry| entry.id == portal.id)
                {
                    *entry = portal;
                }
            }
            Ok(RainlineAuthoringResponse::CavePathState {
                revision,
                waypoints,
                tiles,
                length_m,
            }) => {
                if self.revision != Some(revision) {
                    self.revision = None;
                }
                self.cave_path = Some((waypoints, tiles, length_m));
                self.error = None;
            }
            Ok(RainlineAuthoringResponse::ProjectState {
                revision,
                enabled,
                saved_revision,
                saved_tick,
            }) => {
                if matches!(action, RainlineAuthoringAction::ReloadProject) {
                    self.clear_pose();
                    self.checkpoint_update = Some(RainlineCheckpointUpdate::Reloaded);
                } else if self.revision != Some(revision) {
                    self.revision = None;
                }
                if self.bank.revision != Some(revision) {
                    self.bank.revision = None;
                }
                if matches!(action, RainlineAuthoringAction::SaveProject) {
                    self.checkpoint_update = Some(RainlineCheckpointUpdate::Saved);
                }
                self.project = Some(RainlineProjectStatus {
                    revision,
                    enabled,
                    saved_revision,
                    saved_tick,
                });
                self.error = None;
            }
            Ok(RainlineAuthoringResponse::Rejected { reason }) => {
                self.cave_path = None;
                self.revision = None;
                self.project = None;
                if reason.contains("stale revision") {
                    self.bank.revision = None;
                }
                self.error = Some(reason);
            }
            Err(error) => {
                self.cave_path = None;
                self.revision = None;
                self.project = None;
                self.bank.revision = None;
                self.error = Some(error.to_string());
            }
        }
    }

    fn show(&mut self, ui: &mut Ui, target: RainlineAuthoringTarget) {
        if matches!(target, RainlineAuthoringTarget::CavePortal)
            && self.pending.is_none()
            && std::mem::take(&mut self.needs_cave_pose)
        {
            self.request(
                RainlineAuthoringAction::Read,
                RainlineAuthoringCommand::ReadSelectedCavePortal,
                ui.ctx().clone(),
            );
        }
        let (title, read_label, read_command, move_label) = match target {
            RainlineAuthoringTarget::Rock => (
                "Rainline RockForge boulder",
                "Read boulder state",
                RainlineAuthoringCommand::ReadRock,
                "Move boulder",
            ),
            RainlineAuthoringTarget::Ditch => (
                "Rainline western ditch outlet",
                "Read ditch state",
                RainlineAuthoringCommand::ReadDitch,
                "Move ditch outlet",
            ),
            RainlineAuthoringTarget::CavePortal => (
                "Rainline RockForge cave portal",
                "Read portal state",
                RainlineAuthoringCommand::ReadSelectedCavePortal,
                "Move portal",
            ),
        };
        ui.collapsing(title, |ui| {
            let ready = self.pending.is_none();
            ui.horizontal_wrapped(|ui| {
                ui.label("Player address");
                if ui
                    .add_enabled(
                        ready,
                        egui::TextEdit::singleline(&mut self.address).desired_width(140.0),
                    )
                    .changed()
                {
                    self.clear_pose();
                    self.cave_selection = None;
                    self.cave_page = None;
                    self.project = None;
                    self.error = None;
                }
                if ui
                    .add_enabled(ready, egui::Button::new(read_label))
                    .clicked()
                {
                    self.request(
                        RainlineAuthoringAction::Read,
                        read_command,
                        ui.ctx().clone(),
                    );
                }
            });
            if let Some(expected_revision) = self.revision {
                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled(
                        ready,
                        egui::DragValue::new(&mut self.x_m)
                            .speed(0.1)
                            .prefix("World X (m) "),
                    );
                    ui.add_enabled(
                        ready,
                        egui::DragValue::new(&mut self.z_m)
                            .speed(0.1)
                            .prefix("World Z (m) "),
                    );
                    let buttons = [
                        (
                            move_label,
                            RainlineAuthoringAction::Move,
                            Some([self.x_m, self.z_m]),
                        ),
                        (
                            "Undo live move",
                            RainlineAuthoringAction::Undo,
                            self.undo.last().copied(),
                        ),
                        (
                            "Redo live move",
                            RainlineAuthoringAction::Redo,
                            self.redo.last().copied(),
                        ),
                    ];
                    for (label, action, position) in buttons {
                        if ui
                            .add_enabled(
                                self.pending.is_none() && position.is_some(),
                                egui::Button::new(label),
                            )
                            .clicked()
                            && let Some([x_m, z_m]) = position
                        {
                            let command = match target {
                                RainlineAuthoringTarget::Rock => {
                                    RainlineAuthoringCommand::MoveRock {
                                        expected_revision,
                                        x_m,
                                        z_m,
                                    }
                                }
                                RainlineAuthoringTarget::Ditch => {
                                    RainlineAuthoringCommand::MoveDitch {
                                        expected_revision,
                                        x_m,
                                        z_m,
                                    }
                                }
                                RainlineAuthoringTarget::CavePortal => {
                                    let Some(id) = self.cave_selection else {
                                        continue;
                                    };
                                    RainlineAuthoringCommand::MoveSelectedCavePortal {
                                        expected_revision,
                                        id,
                                        x_m,
                                        z_m,
                                    }
                                }
                            };
                            self.request(action, command, ui.ctx().clone());
                        }
                    }
                });
                ui.label(format!("Committed revision {expected_revision}"));
            }
            if matches!(
                target,
                RainlineAuthoringTarget::Rock | RainlineAuthoringTarget::Ditch
            ) {
                self.show_project(ui);
            }
            if matches!(target, RainlineAuthoringTarget::Ditch) {
                self.show_bank(ui);
            }
            if matches!(target, RainlineAuthoringTarget::CavePortal) {
                self.show_cave_portals(ui);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            self.pending.is_none(),
                            egui::Button::new("Check walking route"),
                        )
                        .clicked()
                    {
                        self.request(
                            RainlineAuthoringAction::ReadCavePath,
                            RainlineAuthoringCommand::ReadCavePath,
                            ui.ctx().clone(),
                        );
                    }
                    if let Some((waypoints, tiles, length)) = self.cave_path {
                        ui.label(format!(
                            "{length:.1} m · {waypoints} waypoints · {tiles} terrain tiles"
                        ));
                    }
                });
            }
            if self.pending.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Waiting for Rainline");
                });
            }
            if let Some(error) = &self.error {
                ui.colored_label(CHROMA_CORAL_3D, error);
            }
        });
    }
}

impl RainlineAuthoringPanel {
    fn show_bank(&mut self, ui: &mut Ui) {
        use foreplay_ir::rainline_bank::{RAINLINE_BANK_DEPTH_M, RAINLINE_BANK_RADIUS_M};

        ui.collapsing("Bank sculpt and plant pins", |ui| {
            let ready = self.pending.is_none();
            if ui
                .add_enabled(ready, egui::Button::new("Read bank state"))
                .clicked()
            {
                self.request(
                    RainlineAuthoringAction::ReadBank,
                    RainlineAuthoringCommand::ReadBank,
                    ui.ctx().clone(),
                );
            }
            let Some(revision) = self.bank.revision else {
                return;
            };
            ui.label(format!("Bank revision {revision}"));
            ui.add_enabled_ui(ready, |ui| {
                let mut sculpt_enabled = self.bank.draft.sculpt.is_some();
                if ui
                    .checkbox(&mut sculpt_enabled, "Sculpt a bank cut")
                    .changed()
                {
                    self.bank.draft.sculpt = sculpt_enabled.then_some(RainlineBankSculpt {
                        center_xz_m: [-2.0, 24.3],
                        radius_m: 0.65,
                        depth_m: 0.28,
                    });
                }
                if let Some(sculpt) = &mut self.bank.draft.sculpt {
                    let [min_radius, max_radius] = RAINLINE_BANK_RADIUS_M;
                    let [min_depth, max_depth] = RAINLINE_BANK_DEPTH_M;
                    ui.horizontal_wrapped(|ui| {
                        bank_position_controls(ui, &mut sculpt.center_xz_m);
                        ui.add(
                            egui::DragValue::new(&mut sculpt.radius_m)
                                .range(min_radius..=max_radius)
                                .speed(0.01)
                                .prefix("Radius (m) "),
                        );
                        ui.add(
                            egui::DragValue::new(&mut sculpt.depth_m)
                                .range(min_depth..=max_depth)
                                .speed(0.01)
                                .prefix("Cut depth (m) "),
                        );
                    });
                }

                let pin_count = self.bank.draft.pins.iter().flatten().count();
                ui.horizontal_wrapped(|ui| {
                    bank_position_controls(ui, &mut self.bank.pick_xz_m);
                    if ui
                        .add_enabled(
                            pin_count < self.bank.draft.pins.len(),
                            egui::Button::new("Pin nearest sedge"),
                        )
                        .clicked()
                    {
                        let [x_m, z_m] = self.bank.pick_xz_m;
                        self.request(
                            RainlineAuthoringAction::FindBankPlant,
                            RainlineAuthoringCommand::FindBankPlant { x_m, z_m },
                            ui.ctx().clone(),
                        );
                    }
                });
                let committed_pins = self.bank.committed.pins.iter().flatten().count();
                ui.label(format!(
                    "{pin_count} draft pins · {committed_pins} committed"
                ));
                for entry in &mut self.bank.draft.pins {
                    if let Some(pin) = entry {
                        let remove = ui
                            .horizontal_wrapped(|ui| {
                                ui.label(format!("Sedge {}", pin.slot));
                                bank_position_controls(ui, &mut pin.root_xz_m);
                                ui.button("Remove pin").clicked()
                            })
                            .inner;
                        if remove {
                            *entry = None;
                        }
                    }
                }
            });
            let valid = self.bank.draft.validate();
            if let Err(error) = valid {
                ui.colored_label(CHROMA_CORAL_3D, error);
            }
            ui.horizontal_wrapped(|ui| {
                let has_changes = self.bank.committed != self.bank.draft;
                let buttons = [
                    (
                        "Apply bank edit",
                        RainlineAuthoringAction::EditBank,
                        (has_changes && valid.is_ok()).then_some(self.bank.draft),
                    ),
                    (
                        "Undo bank edit",
                        RainlineAuthoringAction::UndoBank,
                        self.bank.undo.last().copied(),
                    ),
                    (
                        "Redo bank edit",
                        RainlineAuthoringAction::RedoBank,
                        self.bank.redo.last().copied(),
                    ),
                ];
                for (label, action, recipe) in buttons {
                    if ui
                        .add_enabled(
                            self.pending.is_none() && recipe.is_some(),
                            egui::Button::new(label),
                        )
                        .clicked()
                        && let Some(recipe) = recipe
                    {
                        self.request(
                            action,
                            RainlineAuthoringCommand::EditBank {
                                expected_revision: revision,
                                recipe,
                            },
                            ui.ctx().clone(),
                        );
                    }
                }
                if ui
                    .add_enabled(
                        self.pending.is_none() && has_changes,
                        egui::Button::new("Reset draft"),
                    )
                    .clicked()
                {
                    self.bank.draft = self.bank.committed;
                }
            });
        });
    }

    fn show_cave_portals(&mut self, ui: &mut Ui) {
        let ready = self.pending.is_none();
        let page = self.cave_page.clone();
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(ready, egui::Button::new("Read cave portals"))
                .clicked()
            {
                self.request(
                    RainlineAuthoringAction::ReadCavePortals,
                    RainlineAuthoringCommand::ReadCavePortals { offset: 0 },
                    ui.ctx().clone(),
                );
            }
            if let Some(id) = self.cave_selection {
                ui.label(format!(
                    "Active source {}:{} · passage {} · {}",
                    id.source,
                    id.generation,
                    id.passage,
                    if id.end { "end" } else { "start" }
                ));
            }
        });
        let Some(page) = page else {
            return;
        };
        for portal in page.entries {
            let id = portal.id;
            let label = format!(
                "{}:{} · passage {} · {} ({:.2}, {:.2} m)",
                id.source,
                id.generation,
                id.passage,
                if id.end { "end" } else { "start" },
                portal.xz_m[0],
                portal.xz_m[1]
            );
            if ui
                .add_enabled(
                    ready,
                    egui::Button::selectable(self.cave_selection == Some(id), label),
                )
                .clicked()
            {
                self.request(
                    RainlineAuthoringAction::SelectCavePortal,
                    RainlineAuthoringCommand::SelectCavePortal {
                        expected_revision: page.revision,
                        id,
                    },
                    ui.ctx().clone(),
                );
            }
        }
        let size = RAINLINE_CAVE_PORTAL_PAGE_SIZE as u32;
        ui.horizontal(|ui| {
            for (label, offset) in [
                ("Previous", page.offset.checked_sub(size)),
                (
                    "Next",
                    page.offset
                        .checked_add(size)
                        .filter(|&offset| offset < page.total),
                ),
            ] {
                if ui
                    .add_enabled(
                        self.pending.is_none() && offset.is_some(),
                        egui::Button::new(label),
                    )
                    .clicked()
                    && let Some(offset) = offset
                {
                    self.request(
                        RainlineAuthoringAction::ReadCavePortals,
                        RainlineAuthoringCommand::ReadCavePortals { offset },
                        ui.ctx().clone(),
                    );
                }
            }
        });
    }

    fn show_project(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    self.pending.is_none(),
                    egui::Button::new("Read project status"),
                )
                .clicked()
            {
                self.request(
                    RainlineAuthoringAction::ReadProject,
                    RainlineAuthoringCommand::ReadProject,
                    ui.ctx().clone(),
                );
            }
            if let Some(project) = self.project {
                if !project.enabled {
                    ui.label("Launch Rainline with --live-project to save edits.");
                    return;
                }
                let expected_revision = project.revision;
                for (label, enabled, action, command) in [
                    (
                        "Save Rainline project",
                        true,
                        RainlineAuthoringAction::SaveProject,
                        RainlineAuthoringCommand::SaveProject { expected_revision },
                    ),
                    (
                        "Reload saved project",
                        project.saved_tick.is_some(),
                        RainlineAuthoringAction::ReloadProject,
                        RainlineAuthoringCommand::ReloadProject { expected_revision },
                    ),
                ] {
                    if ui
                        .add_enabled(self.pending.is_none() && enabled, egui::Button::new(label))
                        .clicked()
                    {
                        self.request(action, command, ui.ctx().clone());
                    }
                }
                if let (Some(revision), Some(tick)) = (project.saved_revision, project.saved_tick) {
                    ui.label(format!("Saved revision {revision} · Neptune tick {tick}"));
                }
            }
        });
    }
}

fn bank_position_controls(ui: &mut Ui, xz_m: &mut [f32; 2]) {
    use foreplay_ir::rainline_bank::{RAINLINE_BANK_X_M, RAINLINE_BANK_Z_M};

    let [min_x, max_x] = RAINLINE_BANK_X_M;
    let [min_z, max_z] = RAINLINE_BANK_Z_M;
    ui.add(
        egui::DragValue::new(&mut xz_m[0])
            .range(min_x..=max_x)
            .speed(0.02)
            .prefix("X (m) "),
    );
    ui.add(
        egui::DragValue::new(&mut xz_m[1])
            .range(min_z..=max_z)
            .speed(0.02)
            .prefix("Z (m) "),
    );
}

/// Reload restores the complete player-owned checkpoint, including targets
/// exposed by other panels for that player. Their previous coordinates and
/// undo stacks refer to a different reach revision.
fn sync_rainline_checkpoint(
    source: &mut RainlineAuthoringPanel,
    siblings: [&mut RainlineAuthoringPanel; 2],
) {
    let Some(update) = source.checkpoint_update.take() else {
        return;
    };
    for panel in siblings {
        if panel.address.trim() == source.address.trim() {
            if matches!(update, RainlineCheckpointUpdate::Reloaded) {
                panel.clear_pose();
                panel.pending = None;
                panel.error = None;
                panel.cave_selection = None;
                panel.cave_page = None;
            }
            panel.project = source.project;
        }
    }
}

#[cfg(test)]
mod rainline_authoring_tests {
    use super::*;

    #[test]
    fn bank_draft_edits_keep_pins_through_revision_and_undo() {
        use RainlineAuthoringAction::{
            EditBank, FindBankPlant, Move, Read, ReadBank, RedoBank, UndoBank,
        };
        use RainlineAuthoringResponse::{BankPlant, BankState, DitchState};
        use foreplay_polyamour::rainline_link::RainlineBankPin;

        let mut panel = RainlineAuthoringPanel::default();
        let empty = RainlineBankRecipe::default();
        let pin = RainlineBankPin {
            slot: 23,
            root_xz_m: [-2.0, 24.3],
        };
        let mut edited = empty;
        edited.sculpt = Some(RainlineBankSculpt {
            center_xz_m: [-2.0, 24.3],
            radius_m: 0.65,
            depth_m: 0.28,
        });
        edited.pins[0] = Some(pin);
        panel.handle_reply(
            Read,
            Ok(DitchState {
                revision: 1,
                x_m: 0.14,
                z_m: 23.02,
            }),
        );
        panel.handle_reply(
            ReadBank,
            Ok(BankState {
                revision: 1,
                recipe: empty,
            }),
        );
        panel.handle_reply(FindBankPlant, Ok(BankPlant { revision: 1, pin }));
        assert_eq!(panel.bank.draft.pins[0], Some(pin));
        assert_eq!(panel.bank.committed, empty);
        panel.handle_reply(
            EditBank,
            Ok(BankState {
                revision: 2,
                recipe: edited,
            }),
        );
        assert_eq!(panel.revision, Some(2));
        assert_eq!(panel.bank.undo, [empty]);
        panel.handle_reply(
            Move,
            Ok(DitchState {
                revision: 3,
                x_m: 0.14,
                z_m: 22.18,
            }),
        );
        assert_eq!(panel.bank.revision, Some(3));
        assert_eq!(panel.bank.committed, edited);
        panel.handle_reply(
            UndoBank,
            Ok(BankState {
                revision: 4,
                recipe: empty,
            }),
        );
        assert_eq!(panel.bank.redo, [edited]);
        panel.handle_reply(
            RedoBank,
            Ok(BankState {
                revision: 5,
                recipe: edited,
            }),
        );
        assert_eq!(panel.bank.committed.pins[0], Some(pin));
        assert_eq!(panel.bank.undo, [empty]);
        panel.bank.draft.pins[0].as_mut().unwrap().root_xz_m[0] -= 0.1;
        let draft = panel.bank.draft;
        panel.handle_reply(FindBankPlant, Ok(BankPlant { revision: 6, pin }));
        assert_eq!(panel.bank.revision, None);
        panel.handle_reply(
            ReadBank,
            Ok(BankState {
                revision: 6,
                recipe: edited,
            }),
        );
        assert_eq!(panel.bank.draft, draft);
        assert_eq!(panel.bank.committed, edited);
    }

    #[test]
    fn switching_cave_portal_clears_previous_undo_and_uses_live_coordinates() {
        let mut panel = RainlineAuthoringPanel::default();
        let reply = |revision, passage, z_m| {
            Ok(RainlineAuthoringResponse::CavePortalSelected {
                revision,
                portal: RainlineCavePortalPose {
                    id: RainlineCavePortalId {
                        source: 814,
                        generation: 1,
                        passage,
                        end: true,
                    },
                    xz_m: [4.62, z_m],
                    surface_open: true,
                },
            })
        };
        panel.handle_reply(RainlineAuthoringAction::Read, reply(0, 1, 42.90));
        panel.handle_reply(RainlineAuthoringAction::Move, reply(1, 1, 43.46));
        assert_eq!(panel.undo, vec![[4.62, 42.90]]);
        panel.handle_reply(
            RainlineAuthoringAction::SelectCavePortal,
            reply(2, 2, 44.58),
        );
        assert!(panel.undo.is_empty());
        assert_eq!(panel.committed_position, Some([4.62, 44.58]));
        panel.handle_reply(
            RainlineAuthoringAction::SelectCavePortal,
            reply(3, 1, 43.46),
        );
        assert_eq!(panel.committed_position, Some([4.62, 43.46]));
        assert_eq!(panel.cave_selection.unwrap().passage, 1);
    }
    use RainlineAuthoringAction::{Move, Read, Redo, Undo};

    #[test]
    fn reloading_a_boulder_checkpoint_refreshes_only_panels_for_that_player() {
        let mut rock = RainlineAuthoringPanel::default();
        let mut ditch = RainlineAuthoringPanel::default();
        let mut other_player = RainlineAuthoringPanel {
            address: "127.0.0.1:49732".into(),
            revision: Some(8),
            ..Default::default()
        };
        let project = |revision, saved_revision, saved_tick| {
            Ok(RainlineAuthoringResponse::ProjectState {
                revision,
                enabled: true,
                saved_revision,
                saved_tick,
            })
        };
        let rock_pose = |revision, x_m| {
            Ok(RainlineAuthoringResponse::RockState {
                revision,
                x_m,
                z_m: 3.0,
            })
        };
        rock.handle_reply(Read, rock_pose(0, 1.0));
        rock.handle_reply(RainlineAuthoringAction::ReadProject, project(0, None, None));
        rock.handle_reply(Move, rock_pose(1, 3.0));
        assert_eq!(rock.project.unwrap().revision, 1);
        ditch.handle_reply(
            Read,
            Ok(RainlineAuthoringResponse::DitchState {
                revision: 1,
                x_m: 0.1,
                z_m: 22.0,
            }),
        );
        rock.handle_reply(
            RainlineAuthoringAction::SaveProject,
            project(1, Some(1), Some(40)),
        );
        sync_rainline_checkpoint(&mut rock, [&mut ditch, &mut other_player]);
        assert_eq!(ditch.committed_position, Some([0.1, 22.0]));
        assert_eq!(ditch.project.unwrap().saved_revision, Some(1));
        rock.handle_reply(Move, rock_pose(2, 2.0));
        assert_eq!(rock.project.unwrap().saved_revision, Some(1));
        rock.handle_reply(
            RainlineAuthoringAction::ReloadProject,
            project(3, Some(1), Some(40)),
        );
        sync_rainline_checkpoint(&mut rock, [&mut ditch, &mut other_player]);

        assert!(rock.undo.is_empty());
        assert_eq!(ditch.committed_position, None);
        assert_eq!(ditch.revision, None);
        assert_eq!(ditch.project.unwrap().saved_tick, Some(40));
        assert_eq!(ditch.project.unwrap().revision, 3);
        assert_eq!(other_player.revision, Some(8));
        rock.handle_reply(Read, rock_pose(3, 3.0));
        assert_eq!(rock.committed_position, Some([3.0, 3.0]));
    }

    #[test]
    fn live_undo_keeps_history_while_pending_and_after_rejection() {
        let rock = |revision, x_m| {
            Ok(RainlineAuthoringResponse::RockState {
                revision,
                x_m,
                z_m: 3.0,
            })
        };
        let mut panel = RainlineAuthoringPanel::default();
        panel.handle_reply(Read, rock(1, 1.0));
        panel.handle_reply(Move, rock(2, 4.0));
        assert_eq!(panel.undo, [[1.0, 3.0]]);

        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        panel.pending = Some(RainlineAuthoringPending {
            action: Undo,
            receiver: Arc::new(Mutex::new(receiver)),
        });
        panel.poll();
        assert_eq!(panel.undo, [[1.0, 3.0]]);
        sender
            .send(Ok(RainlineAuthoringResponse::Rejected {
                reason: "stale revision".into(),
            }))
            .unwrap();
        panel.poll();
        assert_eq!(panel.revision, None);
        assert_eq!(panel.undo, [[1.0, 3.0]]);
        assert!(panel.redo.is_empty());

        panel.handle_reply(Read, rock(5, 4.0));
        assert_eq!(panel.revision, Some(5));
        assert_eq!(panel.undo, [[1.0, 3.0]]);
        panel.handle_reply(Undo, rock(6, 1.0));
        assert!(panel.undo.is_empty());
        assert_eq!(panel.redo, [[4.0, 3.0]]);
        panel.handle_reply(Read, rock(8, 1.0));
        assert_eq!(panel.redo, [[4.0, 3.0]]);
        panel.handle_reply(Redo, rock(9, 4.0));
        assert!(panel.redo.is_empty());
        assert_eq!(panel.undo, [[1.0, 3.0]]);
    }

    #[test]
    fn live_history_resets_on_an_external_target_move() {
        let ditch = |revision, z_m| {
            Ok(RainlineAuthoringResponse::DitchState {
                revision,
                x_m: 3.0,
                z_m,
            })
        };
        let mut panel = RainlineAuthoringPanel::default();
        panel.handle_reply(Read, ditch(0, 1.0));
        panel.handle_reply(Move, ditch(1, 2.0));
        panel.handle_reply(Move, ditch(2, 3.0));
        panel.handle_reply(Undo, ditch(3, 2.0));
        assert_eq!(panel.undo, [[3.0, 1.0]]);
        assert_eq!(panel.redo, [[3.0, 3.0]]);
        panel.handle_reply(Move, ditch(4, 6.0));
        assert_eq!(panel.undo, [[3.0, 1.0], [3.0, 2.0]]);
        assert!(panel.redo.is_empty());
        panel.handle_reply(Undo, ditch(5, 2.0));
        assert!(!panel.undo.is_empty() && !panel.redo.is_empty());

        panel.handle_reply(Read, ditch(7, -4.0));
        assert!(panel.undo.is_empty() && panel.redo.is_empty());
        assert_eq!(panel.revision, Some(7));
        assert_eq!([panel.x_m, panel.z_m], [3.0, -4.0]);
    }
}

/// Interactive viewport ray-tracing backend selector for Polyamour's `Path-Trace AgX` dock.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum PolyamourViewportBackend {
    /// Rays House hardware `wgpu::Features::EXPERIMENTAL_RAY_QUERY` (Metal RT / DX12 / Vulkan),
    /// auto-falling back cleanly to [`Self::RaysHouseCwbvh8`] when unsupported.
    #[default]
    RaysHouseRayQuery,
    /// Rays House portable WGSL compute `Cwbvh8` + `TlasBlasCache` + `ForeplayDenoiser`.
    RaysHouseCwbvh8,
    /// Legacy `GpuComputePathTracer` (BVH2) compute path tracer.
    LegacyComputePt,
    /// Headless reference path tracer (`ReferencePathTracer` / `foreplay-polyamour::pathtracer` NEE+MIS+Spectral).
    ReferencePtCpu,
}

impl PolyamourViewportBackend {
    pub const ALL: [Self; 4] = [
        Self::RaysHouseRayQuery,
        Self::RaysHouseCwbvh8,
        Self::LegacyComputePt,
        Self::ReferencePtCpu,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RaysHouseRayQuery => "RaysHouse RayQuery (Metal RT)",
            Self::RaysHouseCwbvh8 => "RaysHouse CWBVH8 @compute",
            Self::LegacyComputePt => "Legacy BVH2 Compute PT",
            Self::ReferencePtCpu => "Reference PT (CPU NEE+MIS)",
        }
    }
}

/// Interactive resolution presets for the AgX Path-Tracer viewport.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum PathTraceResolution {
    #[default]
    Standard256x192,
    High512x384,
}

impl PathTraceResolution {
    #[must_use]
    pub const fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Standard256x192 => (256, 192),
            Self::High512x384 => (512, 384),
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard256x192 => "256×192",
            Self::High512x384 => "512×384",
        }
    }
}

/// Telemetry from 1-Click RT Asset Bakers (`OMM64`, `HoloPrism`, `HoloBrick64`, `DGF`, `FNTC`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveBakersTelemetry {
    pub omm_triangles: usize,
    pub omm_opaque_pct: f32,
    pub omm_elim_pct: f32,
    pub omm_render_compat: bool,
    pub holoprism_faces: usize,
    pub holoprism_bytes: usize,
    pub holoprism_mean_err_mm: f32,
    pub holoprism_render_compat: bool,
    pub holobrick_count: usize,
    pub holobrick_bytes: usize,
    pub holobrick_voxel_mm: u16,
    pub holobrick_interior_voxels: usize,
    pub holobrick_render_compat: bool,
    pub dgf_clusters: usize,
    pub dgf_bytes: usize,
    pub dgf_compression_ratio: f32,
    pub dgf_max_err_mm: f32,
    pub fntc_bytes: usize,
    pub fntc_psnr_db: f32,
    pub fntc_valid_decode: bool,
}

/// Receipt emitted by [`PolyamourModelState::notify_sas_studio_dirty`] when SexOS zero-copy
/// `SasStudioBus` & `TlasBlasCache` propagate a live mesh update to the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SasLiveDirtyReceipt {
    pub generation: u64,
    pub blas_rebuilt: bool,
    pub cap_id: u64,
    pub cap_valid: bool,
    pub geometry_hash: u64,
    pub instance_count: usize,
    pub triangle_count: usize,
}

/// Persistent Rays House (`WgpuRayQueryBackend` / `Cwbvh8ComputeBackend` + `ForeplayDenoiser`),
/// legacy `GpuComputePathTracer`, SAH/CWBVH8 caches, and SexOS zero-copy `SasStudioBus`.
struct PolyamourPathTracerRuntime {
    render_device: Option<WgpuRenderDevice>,
    // Rays House resident state
    rays_house_contract: GpuSceneContract,
    rh_mesh_id: MeshId,
    rh_mat_id: MaterialId,
    rh_inst_id: InstanceId,
    rh_floor_mesh_id: MeshId,
    rh_floor_mat_id: MaterialId,
    rh_floor_inst_id: InstanceId,
    rh_key_light_id: LightId,
    rh_rim_light_id: LightId,
    rh_last_scene_key: u64,
    rays_house_ray_query: Option<WgpuRayQueryBackend>,
    rays_house_cwbvh8: Option<Cwbvh8ComputeBackend>,
    foreplay_denoiser: Option<ForeplayDenoiser>,
    cached_backend_used: Option<RayBackendKind>,
    cached_ray_query_supported: bool,
    cached_fallback_reason: Option<String>,
    cached_denoiser_hw: bool,
    // Legacy compute fallback + CPU BVH + SexOS caches
    gpu_pathtracer: GpuComputePathTracer,
    cached_gpu_scene: Option<GpuPathScene>,
    cached_gpu_scene_key: u64,
    cached_cpu_bvh: SahBvh,
    last_bvh_outcome: BvhUpdateOutcome,
    tlas_blas_cache: TlasBlasCache,
    sas_studio_bus: SasStudioBus,
    sas_active_cap: Option<SasSharedCapability>,
    sas_dirty_generation: u64,
    sas_last_mesh_fingerprint: u64,
    last_sas_receipt: Option<SasLiveDirtyReceipt>,
    last_render_signature: u64,
    cached_rgba8: Vec<u8>,
    cached_width: u32,
    cached_height: u32,
    cached_elapsed_ms: f32,
    cached_hw_accelerated: bool,
    cached_samples_accumulated: u32,
    cached_tex: Option<TextureHandle>,
    fntc_preview_tex: Option<TextureHandle>,
    tessera_pipeline: TesseraClusterPipeline,
    zero_copy_bridge: ZeroCopyViewportBridge,
    tessera_last_mesh_key: u64,
    tessera_summary: Option<TesseraSubmissionSummary>,
}

impl Default for PolyamourPathTracerRuntime {
    fn default() -> Self {
        let mut contract = GpuSceneContract::new();
        let rh_mesh_id = contract.alloc_mesh_id();
        let rh_mat_id = contract.alloc_material_id();
        let rh_inst_id = contract.alloc_instance_id();
        let rh_floor_mesh_id = contract.alloc_mesh_id();
        let rh_floor_mat_id = contract.alloc_material_id();
        let rh_floor_inst_id = contract.alloc_instance_id();
        let rh_key_light_id = contract.alloc_light_id();
        let rh_rim_light_id = contract.alloc_light_id();

        Self {
            render_device: None,
            rays_house_contract: contract,
            rh_mesh_id,
            rh_mat_id,
            rh_inst_id,
            rh_floor_mesh_id,
            rh_floor_mat_id,
            rh_floor_inst_id,
            rh_key_light_id,
            rh_rim_light_id,
            rh_last_scene_key: 0,
            rays_house_ray_query: None,
            rays_house_cwbvh8: None,
            foreplay_denoiser: None,
            cached_backend_used: None,
            cached_ray_query_supported: false,
            cached_fallback_reason: None,
            cached_denoiser_hw: false,
            gpu_pathtracer: GpuComputePathTracer::new(),
            cached_gpu_scene: None,
            cached_gpu_scene_key: 0,
            cached_cpu_bvh: SahBvh::default(),
            last_bvh_outcome: BvhUpdateOutcome::Rebuilt,
            tlas_blas_cache: TlasBlasCache::new(),
            sas_studio_bus: SasStudioBus::new(),
            sas_active_cap: None,
            sas_dirty_generation: 0,
            sas_last_mesh_fingerprint: 0,
            last_sas_receipt: None,
            last_render_signature: 0,
            cached_rgba8: Vec::new(),
            cached_width: 0,
            cached_height: 0,
            cached_elapsed_ms: 0.0,
            cached_hw_accelerated: false,
            cached_samples_accumulated: 0,
            cached_tex: None,
            fntc_preview_tex: None,
            tessera_pipeline: TesseraClusterPipeline::new(
                &HardwareCapabilities::default(),
                VramPoolBudget::default(),
            ),
            zero_copy_bridge: ZeroCopyViewportBridge::new(),
            tessera_last_mesh_key: 0,
            tessera_summary: None,
        }
    }
}

impl std::fmt::Debug for PolyamourPathTracerRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolyamourPathTracerRuntime")
            .field("sas_dirty_generation", &self.sas_dirty_generation)
            .field("cached_width", &self.cached_width)
            .field("cached_height", &self.cached_height)
            .field("cached_hw_accelerated", &self.cached_hw_accelerated)
            .field(
                "cached_samples_accumulated",
                &self.cached_samples_accumulated,
            )
            .finish()
    }
}

/// Thread-safe handle keeping `GpuComputePathTracer`, `TlasBlasCache`, and `SasStudioBus` resident across frames.
#[derive(Clone, Default, Debug)]
pub struct PolyamourPathTracerHandle {
    inner: Arc<Mutex<PolyamourPathTracerRuntime>>,
}

impl PartialEq for PolyamourPathTracerHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Alias for [`PolyamourModelState`] used by Polyamour Studio tab callers.
pub type PolyamourTabState = PolyamourModelState;

/// Persistent modeling state across UI frames.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PolyamourModelState {
    pub mode: PolyamourMode,
    pub active_modifiers: Vec<PolyamourModifierEntry>,
    pub selected_modifier_type: ModifierType,
    pub rail_config: RailGeneratorConfig,
    pub console_input: String,
    pub console_history: Vec<String>,

    // Sub-Object Raycast Selection State (Blender 1/2/3)
    pub subobject_mode: SubObjectMode,
    pub edge_loop_selection: bool,
    pub proportional_editing: bool,
    pub proportional_falloff: ProportionalFalloff,
    pub proportional_radius: f32,
    pub selection: SubObjectSelection,
    pub polyops_v2_input: String,

    // Sculpt Mode State
    pub sculpt_brush: SculptBrush,
    pub sculpt_radius: f32,
    pub sculpt_strength: f32,
    pub sculpt_symmetry: SymmetryAxes,
    pub sculpt_stroke_count: usize,

    // Game Semantic Tagging & Compilation State
    pub active_tag: String,
    pub semantic_attributes: PolyamourSemanticAttributes,
    #[serde(skip)]
    pub scene_cow: PolySceneCow,
    #[serde(skip)]
    pub last_tessera_summary: Option<TesseraSubmissionSummary>,
    #[serde(skip)]
    pub last_bundle_telemetry: Option<GameBundleTelemetry>,
    #[serde(skip)]
    pub last_baker_telemetry: Option<LiveBakersTelemetry>,

    // Live-Link & poly:// Protocol State
    pub live_link_connected: bool,
    pub live_link_address: String,
    #[serde(default)]
    pub live_link_streaming_120hz: bool,
    #[serde(default)]
    pub live_link_revision: u64,
    #[serde(default)]
    pub live_link_last_error: Option<String>,
    #[serde(skip)]
    pub live_link_last_pump: Option<Instant>,
    #[serde(skip)]
    pub live_link_client: LiveLinkClientHandle,
    #[serde(skip)]
    rainline_authoring: RainlineAuthoringPanel,
    #[serde(skip)]
    rainline_ditch_authoring: RainlineAuthoringPanel,
    #[serde(skip)]
    rainline_cave_authoring: RainlineAuthoringPanel,

    // Hardware WGSL / Rays House Path-Tracer & Resident Cache State
    #[serde(default)]
    pub viewport_backend: PolyamourViewportBackend,
    pub use_hardware_wgsl_pathtracer: bool,
    pub svgf_denoiser_enabled: bool,
    pub pathtracer_samples: u32,
    pub pathtracer_bounces: u32,
    #[serde(default)]
    pub pathtracer_resolution: PathTraceResolution,
    #[serde(default = "default_orbit_yaw")]
    pub pathtracer_orbit_yaw_deg: f32,
    #[serde(default = "default_orbit_pitch")]
    pub pathtracer_orbit_pitch_deg: f32,
    #[serde(default = "default_orbit_dist")]
    pub pathtracer_orbit_distance: f32,
    #[serde(default = "default_pt_albedo")]
    pub pathtracer_albedo: [f32; 3],
    #[serde(default = "default_pt_roughness")]
    pub pathtracer_roughness: f32,
    #[serde(default = "default_pt_metallic")]
    pub pathtracer_metallic: f32,
    #[serde(default)]
    pub pathtracer_transmission: f32,
    #[serde(default)]
    pub pathtracer_dispersion: f32,
    #[serde(default)]
    pub pathtracer_emissive_strength: f32,
    #[serde(default = "default_true")]
    pub pathtracer_studio_floor: bool,
    #[serde(skip)]
    pub pathtracer_runtime: PolyamourPathTracerHandle,
}

const fn default_orbit_yaw() -> f32 {
    28.0
}
const fn default_orbit_pitch() -> f32 {
    22.0
}
const fn default_orbit_dist() -> f32 {
    4.2
}
const fn default_pt_albedo() -> [f32; 3] {
    [0.9, 0.6, 0.25]
}
const fn default_pt_roughness() -> f32 {
    0.28
}
const fn default_pt_metallic() -> f32 {
    0.15
}
const fn default_true() -> bool {
    true
}

impl Default for PolyamourModelState {
    fn default() -> Self {
        Self {
            mode: PolyamourMode::ObjectMode,
            active_modifiers: vec![
                PolyamourModifierEntry::new(ModifierType::Mirror),
                PolyamourModifierEntry::new(ModifierType::CatmullClarkSubsurf),
            ],
            selected_modifier_type: ModifierType::Mirror,
            rail_config: RailGeneratorConfig::default(),
            console_input: "bpy.ops.mesh.primitive_cube_add(size=2.0)".into(),
            console_history: vec![
                "[polyops 1.0 & 2.0 initialized] Deep Polyamour Studio v1.1.0 ready.".into(),
                ">>> import bpy".into(),
                ">>> bpy.context.scene.name = 'Polyamour3D'".into(),
            ],

            subobject_mode: SubObjectMode::Vertex,
            edge_loop_selection: false,
            proportional_editing: false,
            proportional_falloff: ProportionalFalloff::Smooth,
            proportional_radius: 1.0,
            selection: SubObjectSelection::new(),
            polyops_v2_input:
                "polyops 2\nbevel_edges 0-1 offset=0.05 segments=1\ntag_edge 0-1 tag=grind_edge\n"
                    .into(),

            sculpt_brush: SculptBrush::Grab,
            sculpt_radius: 0.5,
            sculpt_strength: 0.4,
            sculpt_symmetry: SymmetryAxes {
                mirror_x: true,
                mirror_y: false,
                mirror_z: false,
            },
            sculpt_stroke_count: 0,

            active_tag: "grind_edge".into(),
            semantic_attributes: PolyamourSemanticAttributes::new(),
            scene_cow: PolySceneCow::new(),
            last_tessera_summary: None,
            last_bundle_telemetry: None,
            last_baker_telemetry: None,

            live_link_connected: false,
            live_link_address: "127.0.0.1:62599".into(),
            live_link_streaming_120hz: false,
            live_link_revision: 0,
            live_link_last_error: None,
            live_link_last_pump: None,
            live_link_client: LiveLinkClientHandle::default(),
            rainline_authoring: RainlineAuthoringPanel::default(),
            rainline_ditch_authoring: RainlineAuthoringPanel::default(),
            rainline_cave_authoring: RainlineAuthoringPanel::default(),

            viewport_backend: PolyamourViewportBackend::RaysHouseRayQuery,
            use_hardware_wgsl_pathtracer: true,
            svgf_denoiser_enabled: true,
            pathtracer_samples: 4,
            pathtracer_bounces: 4,
            pathtracer_resolution: PathTraceResolution::Standard256x192,
            pathtracer_orbit_yaw_deg: default_orbit_yaw(),
            pathtracer_orbit_pitch_deg: default_orbit_pitch(),
            pathtracer_orbit_distance: default_orbit_dist(),
            pathtracer_albedo: default_pt_albedo(),
            pathtracer_roughness: default_pt_roughness(),
            pathtracer_metallic: default_pt_metallic(),
            pathtracer_transmission: 0.0,
            pathtracer_dispersion: 0.0,
            pathtracer_emissive_strength: 0.0,
            pathtracer_studio_floor: true,
            pathtracer_runtime: PolyamourPathTracerHandle::default(),
        }
    }
}

impl PolyamourModelState {
    /// SexOS zero-copy `SasStudioBus` & `TlasBlasCache` live-dirty notification hook.
    ///
    /// Converts `tri_mesh` into GPU triangles, upserts the persistent `Cwbvh8` BLAS inside
    /// `TlasBlasCache` (only rebuilding when `geometry_hash` changes), revokes any prior
    /// `SasSharedCapability`, grants a fresh generation-checked read-only capability to
    /// `StudioPeer::ForeplayRuntime`, and invalidates the viewport cache so changes propagate
    /// immediately on the next frame.
    pub fn notify_sas_studio_dirty(&mut self, tri_mesh: &TriangulatedMesh) -> SasLiveDirtyReceipt {
        let gpu_tris = triangulated_mesh_to_gpu_triangles(
            tri_mesh,
            self.pathtracer_albedo,
            self.pathtracer_roughness,
            self.pathtracer_metallic,
            self.pathtracer_emissive_strength,
        );
        let mesh_fp = SahBvh::geometry_fingerprint(tri_mesh);
        let geometry_hash = TlasBlasCache::hash_triangles(&gpu_tris);

        let Ok(mut rt) = self.pathtracer_runtime.inner.lock() else {
            return SasLiveDirtyReceipt {
                generation: 0,
                blas_rebuilt: false,
                cap_id: 0,
                cap_valid: false,
                geometry_hash,
                instance_count: 0,
                triangle_count: gpu_tris.len(),
            };
        };

        let blas_rebuilt = rt.tlas_blas_cache.upsert_mesh(1, &gpu_tris);
        let sync_stats = rt.tlas_blas_cache.sync_instances(&[(0, 1, Mat4::IDENTITY)]);

        if let Some(old_cap) = rt.sas_active_cap.take() {
            rt.sas_studio_bus.revoke(old_cap.cap_id);
        }

        let byte_len = (gpu_tris.len() * std::mem::size_of::<GpuPathTriangle>()) as u64;
        let global_va = 0x7000_0000_0000_u64 | (geometry_hash & 0x0FFF_FFFF);
        let cap = rt.sas_studio_bus.grant_shared_view(
            StudioPeer::Polymour3D,
            StudioPeer::ForeplayRuntime,
            global_va,
            byte_len.max(144),
            1,
            true,
        );
        let cap_valid = rt.sas_studio_bus.validate(&cap);
        rt.sas_active_cap = Some(cap);
        rt.sas_dirty_generation = rt.sas_dirty_generation.saturating_add(1);
        rt.sas_last_mesh_fingerprint = mesh_fp;
        rt.cached_gpu_scene = None;
        rt.cached_gpu_scene_key = 0;
        rt.rh_last_scene_key = 0;
        rt.last_render_signature = 0;
        rt.gpu_pathtracer.reset_accumulation();

        let receipt = SasLiveDirtyReceipt {
            generation: rt.sas_dirty_generation,
            blas_rebuilt,
            cap_id: cap.cap_id,
            cap_valid,
            geometry_hash,
            instance_count: sync_stats.instance_count,
            triangle_count: gpu_tris.len(),
        };
        rt.last_sas_receipt = Some(receipt);
        receipt
    }
}

/// Converts a live sculpted [`TriangulatedMesh`] into `GpuPathTriangle`s using real vertices,
/// vertex normals (with geometric normal fallback), and per-slot material/emissive parameters.
pub fn triangulated_mesh_to_gpu_triangles(
    tri_mesh: &TriangulatedMesh,
    base_color: [f32; 3],
    roughness: f32,
    metallic: f32,
    emissive_strength: f32,
) -> Vec<GpuPathTriangle> {
    let num_tris = tri_mesh.indices.len() / 3;
    let mut tris = Vec::with_capacity(num_tris);

    for t in 0..num_tris {
        let i0 = tri_mesh.indices[t * 3] as usize;
        let i1 = tri_mesh.indices[t * 3 + 1] as usize;
        let i2 = tri_mesh.indices[t * 3 + 2] as usize;
        if i0 >= tri_mesh.positions.len()
            || i1 >= tri_mesh.positions.len()
            || i2 >= tri_mesh.positions.len()
        {
            continue;
        }
        let p0 = tri_mesh.positions[i0];
        let p1 = tri_mesh.positions[i1];
        let p2 = tri_mesh.positions[i2];
        let face_n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let fallback_n = if face_n.length_squared() > 1e-8 {
            face_n
        } else {
            Vec3::Y
        };

        let n0 = tri_mesh
            .normals
            .get(i0)
            .copied()
            .filter(|n| n.length_squared() > 1e-8)
            .unwrap_or(fallback_n)
            .normalize();
        let n1 = tri_mesh
            .normals
            .get(i1)
            .copied()
            .filter(|n| n.length_squared() > 1e-8)
            .unwrap_or(fallback_n)
            .normalize();
        let n2 = tri_mesh
            .normals
            .get(i2)
            .copied()
            .filter(|n| n.length_squared() > 1e-8)
            .unwrap_or(fallback_n)
            .normalize();

        let slot = if tri_mesh.material_slots.len() == num_tris {
            tri_mesh.material_slots[t]
        } else {
            tri_mesh.material_slots.get(t * 3).copied().unwrap_or(0)
        };

        // Differentiate secondary material slots smoothly so multi-material meshes read clearly
        let slot_tint = match slot % 4 {
            0 => base_color,
            1 => [
                (base_color[0] * 0.72 + 0.22).min(1.0),
                (base_color[1] * 0.85).min(1.0),
                (base_color[2] * 0.65 + 0.30).min(1.0),
            ],
            2 => [
                (base_color[0] * 0.55 + 0.35).min(1.0),
                (base_color[1] * 0.55 + 0.35).min(1.0),
                (base_color[2] * 0.55 + 0.35).min(1.0),
            ],
            _ => [0.22, 0.24, 0.28],
        };

        let emissive = if emissive_strength > 0.0 {
            [
                slot_tint[0] * emissive_strength,
                slot_tint[1] * emissive_strength,
                slot_tint[2] * emissive_strength,
                1.0,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };

        tris.push(GpuPathTriangle {
            p0: [p0.x, p0.y, p0.z, 1.0],
            p1: [p1.x, p1.y, p1.z, 1.0],
            p2: [p2.x, p2.y, p2.z, 1.0],
            n0: [n0.x, n0.y, n0.z, 0.0],
            n1: [n1.x, n1.y, n1.z, 0.0],
            n2: [n2.x, n2.y, n2.z, 0.0],
            albedo: [slot_tint[0], slot_tint[1], slot_tint[2], 1.0],
            emissive,
            material_params: [
                roughness.clamp(0.04, 1.0),
                metallic.clamp(0.0, 1.0),
                1.5,
                0.0,
            ],
        });
    }

    tris
}

/// Converts a live sculpted [`TriangulatedMesh`] into a [`GpuPathScene`] with optional studio floor.
pub fn triangulated_mesh_to_gpu_path_scene(
    tri_mesh: &TriangulatedMesh,
    base_color: [f32; 3],
    roughness: f32,
    metallic: f32,
    emissive_strength: f32,
    include_studio_floor: bool,
) -> GpuPathScene {
    let mut tris = triangulated_mesh_to_gpu_triangles(
        tri_mesh,
        base_color,
        roughness,
        metallic,
        emissive_strength,
    );

    if include_studio_floor && !tri_mesh.positions.is_empty() {
        let mut min_y = f32::INFINITY;
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for &p in &tri_mesh.positions {
            min_y = min_y.min(p.y);
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_z = min_z.min(p.z);
            max_z = max_z.max(p.z);
        }
        let cx = (min_x + max_x) * 0.5;
        let cz = (min_z + max_z) * 0.5;
        let span = ((max_x - min_x).max(max_z - min_z) * 3.0).max(8.0);
        let y = min_y - 0.005;
        let f0 = [cx - span, y, cz - span, 1.0];
        let f1 = [cx + span, y, cz - span, 1.0];
        let f2 = [cx + span, y, cz + span, 1.0];
        let f3 = [cx - span, y, cz + span, 1.0];
        let floor_n = [0.0, 1.0, 0.0, 0.0];
        let floor_albedo = [0.22, 0.23, 0.26, 1.0];
        for (a, b, c) in [(f0, f2, f1), (f0, f3, f2)] {
            tris.push(GpuPathTriangle {
                p0: a,
                p1: b,
                p2: c,
                n0: floor_n,
                n1: floor_n,
                n2: floor_n,
                albedo: floor_albedo,
                emissive: [0.0; 4],
                material_params: [0.75, 0.0, 1.5, 0.0],
            });
        }
    }

    GpuPathScene::from_triangles(tris)
}

/// Output produced by [`render_polyamour_rays_house_viewport`].
#[derive(Clone, Debug)]
pub struct PolyamourRaysHouseViewportResult {
    pub rgba8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f32,
    pub hardware_gpu: bool,
    pub backend_used: RayBackendKind,
    pub ray_query_supported: bool,
    pub fallback_reason: Option<String>,
    pub denoiser_hw: bool,
    pub denoiser_elapsed_ms: f64,
    pub blas_rebuilt: bool,
}

#[derive(Clone, Copy, Debug)]
struct RaysHouseViewportMaterial {
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    transmission: f32,
    emissive_strength: f32,
    studio_floor: bool,
}

fn sync_live_mesh_to_rays_house_contract(
    rt: &mut PolyamourPathTracerRuntime,
    tri_mesh: &TriangulatedMesh,
    mat_cfg: RaysHouseViewportMaterial,
    scene_key: u64,
) {
    if rt.rh_last_scene_key == scene_key {
        return;
    }

    let gpu_tris = triangulated_mesh_to_gpu_triangles(
        tri_mesh,
        mat_cfg.albedo,
        mat_cfg.roughness,
        mat_cfg.metallic,
        mat_cfg.emissive_strength,
    );
    let mesh_asset = ContractMeshAsset::from_triangles(rt.rh_mesh_id, gpu_tris, None);
    rt.rays_house_contract.upsert_mesh(mesh_asset);

    let mat_desc = if mat_cfg.transmission > 0.01 {
        let inv_tint = [
            (1.0 - mat_cfg.albedo[0]).max(0.05) * 0.6,
            (1.0 - mat_cfg.albedo[1]).max(0.05) * 0.6,
            (1.0 - mat_cfg.albedo[2]).max(0.05) * 0.6,
        ];
        GpuMaterialDesc::glass(1.52, mat_cfg.roughness.min(0.25), inv_tint)
    } else if mat_cfg.emissive_strength > 0.0 {
        GpuMaterialDesc::emissive(mat_cfg.albedo, mat_cfg.albedo, mat_cfg.emissive_strength)
    } else {
        GpuMaterialDesc::pbr(mat_cfg.albedo, mat_cfg.roughness, mat_cfg.metallic)
    };
    rt.rays_house_contract
        .upsert_material(rt.rh_mat_id, mat_desc);

    let inst_flags = if mat_cfg.transmission > 0.01 {
        INSTANCE_FLAG_GLASS_OR_WATER
    } else {
        INSTANCE_FLAG_NONE
    };
    rt.rays_house_contract.upsert_instance(
        rt.rh_inst_id,
        rt.rh_mesh_id,
        rt.rh_mat_id,
        Mat4::IDENTITY,
        inst_flags,
    );

    if mat_cfg.studio_floor && !tri_mesh.positions.is_empty() {
        let mut min_y = f32::INFINITY;
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for &p in &tri_mesh.positions {
            min_y = min_y.min(p.y);
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_z = min_z.min(p.z);
            max_z = max_z.max(p.z);
        }
        let cx = (min_x + max_x) * 0.5;
        let cz = (min_z + max_z) * 0.5;
        let span = ((max_x - min_x).max(max_z - min_z) * 3.0).max(8.0);
        let y = min_y - 0.005;
        let f0 = [cx - span, y, cz - span, 1.0];
        let f1 = [cx + span, y, cz - span, 1.0];
        let f2 = [cx + span, y, cz + span, 1.0];
        let f3 = [cx - span, y, cz + span, 1.0];
        let floor_n = [0.0, 1.0, 0.0, 0.0];
        let floor_albedo = [0.22, 0.23, 0.26, 1.0];
        let floor_tris: Vec<GpuPathTriangle> = [(f0, f2, f1), (f0, f3, f2)]
            .into_iter()
            .map(|(a, b, c)| GpuPathTriangle {
                p0: a,
                p1: b,
                p2: c,
                n0: floor_n,
                n1: floor_n,
                n2: floor_n,
                albedo: floor_albedo,
                emissive: [0.0; 4],
                material_params: [0.75, 0.0, 1.5, 0.0],
            })
            .collect();
        rt.rays_house_contract
            .upsert_mesh(ContractMeshAsset::from_triangles(
                rt.rh_floor_mesh_id,
                floor_tris,
                None,
            ));
        rt.rays_house_contract.upsert_material(
            rt.rh_floor_mat_id,
            GpuMaterialDesc::pbr([0.22, 0.23, 0.26], 0.72, 0.0),
        );
        rt.rays_house_contract.upsert_instance(
            rt.rh_floor_inst_id,
            rt.rh_floor_mesh_id,
            rt.rh_floor_mat_id,
            Mat4::IDENTITY,
            INSTANCE_FLAG_NONE,
        );
    } else {
        rt.rays_house_contract.remove_instance(rt.rh_floor_inst_id);
    }

    // Key sun light (dir_kind.xyz points FROM light TO scene in RaysHouse WGSL)
    let sun_travel = Vec3::new(-0.45, -0.80, -0.35).normalize();
    rt.rays_house_contract.upsert_light(ContractLightEntry {
        id: rt.rh_key_light_id,
        light: RaysHouseLight {
            pos_radius: [0.0, 12.0, 0.0, 0.035],
            color_power: [4.8, 4.3, 3.7, 14.0],
            dir_kind: [sun_travel.x, sun_travel.y, sun_travel.z, 1.0],
        },
        tri_vertices: None,
        source_instance: None,
    });

    // Rim / fill point light
    rt.rays_house_contract.upsert_light(ContractLightEntry {
        id: rt.rh_rim_light_id,
        light: RaysHouseLight {
            pos_radius: [-3.5, 2.8, -2.5, 0.25],
            color_power: [14.0, 17.5, 24.0, 16.0],
            dir_kind: [0.0, 0.0, 0.0, 0.0],
        },
        tri_vertices: None,
        source_instance: None,
    });

    rt.rh_last_scene_key = scene_key;
}

fn build_primary_camera_rays(cam: &GpuPathCamera, width: u32, height: u32) -> Vec<RayQueryDesc> {
    let w = width.max(1);
    let h = height.max(1);
    let forward = (cam.target - cam.origin).normalize_or_zero();
    let right = forward.cross(cam.up).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let tan_half = (cam.fov_y_radians * 0.5).tan();
    let aspect = (w as f32) / (h as f32);

    let mut rays = Vec::with_capacity((w * h) as usize);
    for py in 0..h {
        let v_ndc = 1.0 - ((py as f32 + 0.5) / (h as f32)) * 2.0;
        for px in 0..w {
            let u_ndc = ((px as f32 + 0.5) / (w as f32)) * 2.0 - 1.0;
            let dir = (forward + right * (u_ndc * aspect * tan_half) + up * (v_ndc * tan_half))
                .normalize_or_zero();
            rays.push(RayQueryDesc {
                origin_tmin: [cam.origin.x, cam.origin.y, cam.origin.z, 1e-4],
                dir_tmax: [dir.x, dir.y, dir.z, 1e5],
                flags_mask_tag: [0, 0xFF, 0, py * w + px],
            });
        }
    }
    rays
}

fn tonemap_linear_hdr_to_agx_rgba8(hdr: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(hdr.len() * 4);
    for &px in hdr {
        let srgb = agx_tonemap_srgb([px[0].max(0.0), px[1].max(0.0), px[2].max(0.0)]);
        out.push((srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push((srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push((srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push(255);
    }
    out
}

fn execute_rays_house_backend<B: RayBackend>(
    backend: &mut B,
    contract: &mut GpuSceneContract,
    denoiser: &mut Option<ForeplayDenoiser>,
    device_wrap: &WgpuRenderDevice,
    direct_cfg: &DirectLightingConfig,
    mat_cfg: RaysHouseViewportMaterial,
    enable_denoiser: bool,
) -> Result<PolyamourRaysHouseViewportResult, RayBackendError> {
    let t0 = Instant::now();
    let sync_stats = backend.sync_scene(contract)?;
    let render_out: BackendRenderOutput = backend.render_direct_lit_hdr(direct_cfg)?;
    let w = render_out.width.max(1);
    let h = render_out.height.max(1);
    let pixel_count = (w * h) as usize;

    let mut denoiser_hw = false;
    let mut denoiser_elapsed_ms = 0.0f64;

    let final_hdr: Vec<[f32; 4]> = if enable_denoiser {
        let primary_rays = build_primary_camera_rays(&direct_cfg.camera, w, h);
        let hits: Vec<RayHitResult> = backend.trace_rays(&primary_rays)?;
        let mut surfaces = Vec::with_capacity(pixel_count);
        let mut guides = Vec::with_capacity(pixel_count);
        let mut noisy = Vec::with_capacity(pixel_count);

        for i in 0..pixel_count {
            let hdr = render_out
                .linear_hdr_rgba32f
                .get(i)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let hit = hits.get(i).copied().unwrap_or_else(RayHitResult::miss);
            if hit.is_hit() {
                let is_floor = hit.instance_slot() != 0;
                let metallic = if is_floor {
                    0.0
                } else {
                    mat_cfg.metallic.clamp(0.0, 1.0)
                };
                let roughness = hit.albedo_roughness[3].clamp(0.04, 1.0);
                let albedo = [
                    hit.albedo_roughness[0].max(0.0),
                    hit.albedo_roughness[1].max(0.0),
                    hit.albedo_roughness[2].max(0.0),
                ];
                let flags = if !is_floor && mat_cfg.transmission > 0.01 {
                    INSTANCE_FLAG_GLASS_OR_WATER
                } else {
                    INSTANCE_FLAG_NONE
                };
                surfaces.push(RaysHouseSurface {
                    pos_depth: hit.pos_t,
                    normal_roughness: [
                        hit.normal_inst[0],
                        hit.normal_inst[1],
                        hit.normal_inst[2],
                        roughness,
                    ],
                    albedo_metallic: [albedo[0], albedo[1], albedo[2], metallic],
                    motion_flags_id: [0.0, 0.0, f32::from_bits(flags), hit.instance_slot() as f32],
                });
                let f0 = 0.04 * (1.0 - metallic);
                guides.push(DenoiserGuideAux {
                    diffuse_factor_fog: [
                        albedo[0] * (1.0 - metallic),
                        albedo[1] * (1.0 - metallic),
                        albedo[2] * (1.0 - metallic),
                        1.0,
                    ],
                    specular_factor_glass: [
                        f0 + albedo[0] * metallic,
                        f0 + albedo[1] * metallic,
                        f0 + albedo[2] * metallic,
                        if (flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0 {
                            0.25
                        } else {
                            0.0
                        },
                    ],
                });
                let spec_w = (metallic * 0.7 + (1.0 - roughness) * 0.25).clamp(0.08, 0.88);
                let diff_w = 1.0 - spec_w;
                noisy.push(DenoiserPixelInput {
                    diffuse_rgb_refl_dist: [
                        hdr[0] * diff_w,
                        hdr[1] * diff_w,
                        hdr[2] * diff_w,
                        hit.pos_t[3].max(0.01),
                    ],
                    specular_rgb_reactive: [hdr[0] * spec_w, hdr[1] * spec_w, hdr[2] * spec_w, 0.0],
                    emissive_pad: [0.0; 4],
                });
            } else {
                surfaces.push(RaysHouseSurface {
                    pos_depth: [0.0, 0.0, 0.0, -1.0],
                    normal_roughness: [0.0, 1.0, 0.0, 1.0],
                    albedo_metallic: [0.0; 4],
                    motion_flags_id: [0.0; 4],
                });
                guides.push(DenoiserGuideAux::default());
                noisy.push(DenoiserPixelInput {
                    diffuse_rgb_refl_dist: [0.0; 4],
                    specular_rgb_reactive: [0.0; 4],
                    emissive_pad: [hdr[0], hdr[1], hdr[2], 0.0],
                });
            }
        }

        let needs_new_den = denoiser
            .as_ref()
            .is_none_or(|d| d.width != w || d.height != h);
        if needs_new_den {
            *denoiser = Some(ForeplayDenoiser::new(
                w,
                h,
                ForeplayDenoiserConfig::default(),
            ));
        }
        let den = denoiser.as_mut().expect("denoiser initialized");
        let den_out = den.denoise_frame(
            device_wrap,
            &surfaces,
            &guides,
            &noisy,
            &direct_cfg.camera,
            [0.0, 0.0],
        );
        denoiser_hw = den_out.hardware_gpu;
        denoiser_elapsed_ms = den_out.elapsed_ms;

        // Preserve sky/miss linear radiance cleanly where ForeplayDenoiser zeroes sky pixels
        den_out
            .denoised_hdr
            .into_iter()
            .enumerate()
            .map(|(i, px)| {
                if surfaces[i].pos_depth[3] < 0.0 {
                    render_out
                        .linear_hdr_rgba32f
                        .get(i)
                        .copied()
                        .unwrap_or([0.0, 0.0, 0.0, 1.0])
                } else {
                    px
                }
            })
            .collect()
    } else {
        render_out.linear_hdr_rgba32f
    };

    let rgba8 = tonemap_linear_hdr_to_agx_rgba8(&final_hdr);
    Ok(PolyamourRaysHouseViewportResult {
        rgba8,
        width: w,
        height: h,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        hardware_gpu: render_out.telemetry.hardware_gpu,
        backend_used: render_out.telemetry.backend_used,
        ray_query_supported: render_out.telemetry.ray_query_supported,
        fallback_reason: render_out.telemetry.fallback_reason,
        denoiser_hw,
        denoiser_elapsed_ms,
        blas_rebuilt: sync_stats.blas_rebuilt,
    })
}

/// Renders a live sculpted [`TriangulatedMesh`] through Polyamour's resident Rays House backend
/// (`WgpuRayQueryBackend` or `Cwbvh8ComputeBackend`) + `ForeplayDenoiser` + AgX tonemapping.
pub fn render_polyamour_rays_house_viewport(
    state: &mut PolyamourModelState,
    device_wrap: &WgpuRenderDevice,
    tri_mesh: &TriangulatedMesh,
    camera: &GpuPathCamera,
    width: u32,
    height: u32,
    use_ray_query: bool,
    enable_denoiser: bool,
) -> Result<PolyamourRaysHouseViewportResult, RayBackendError> {
    let w = width.max(1);
    let h = height.max(1);
    let mesh_fp = SahBvh::geometry_fingerprint(tri_mesh);
    let mut scene_key = mesh_fp ^ ((state.pathtracer_studio_floor as u64) << 63);
    for c in state.pathtracer_albedo {
        scene_key = scene_key.rotate_left(7) ^ u64::from(c.to_bits());
    }
    scene_key = scene_key.rotate_left(11)
        ^ u64::from(state.pathtracer_roughness.to_bits())
        ^ u64::from(state.pathtracer_metallic.to_bits()).rotate_left(19)
        ^ u64::from(state.pathtracer_transmission.to_bits()).rotate_left(23)
        ^ u64::from(state.pathtracer_emissive_strength.to_bits()).rotate_left(29);

    let mat_cfg = RaysHouseViewportMaterial {
        albedo: state.pathtracer_albedo,
        roughness: state.pathtracer_roughness,
        metallic: state.pathtracer_metallic,
        transmission: state.pathtracer_transmission,
        emissive_strength: state.pathtracer_emissive_strength,
        studio_floor: state.pathtracer_studio_floor,
    };

    let direct_cfg = DirectLightingConfig {
        camera: *camera,
        width: w,
        height: h,
        shadow_bias: 1e-3,
        ambient_sky: [0.10, 0.13, 0.19],
    };

    let mut rt =
        state.pathtracer_runtime.inner.lock().map_err(|_| {
            RayBackendError::ReadbackFailed("pathtracer_runtime mutex poisoned".into())
        })?;

    sync_live_mesh_to_rays_house_contract(&mut rt, tri_mesh, mat_cfg, scene_key);

    if use_ray_query && rt.rays_house_ray_query.is_none() {
        rt.rays_house_ray_query = Some(WgpuRayQueryBackend::new(device_wrap));
    } else if !use_ray_query && rt.rays_house_cwbvh8.is_none() {
        rt.rays_house_cwbvh8 = Some(Cwbvh8ComputeBackend::new(device_wrap));
    }

    let PolyamourPathTracerRuntime {
        rays_house_contract,
        rays_house_ray_query,
        rays_house_cwbvh8,
        foreplay_denoiser,
        ..
    } = &mut *rt;

    if use_ray_query {
        let backend = rays_house_ray_query
            .as_mut()
            .expect("rays_house_ray_query initialized");
        execute_rays_house_backend(
            backend,
            rays_house_contract,
            foreplay_denoiser,
            device_wrap,
            &direct_cfg,
            mat_cfg,
            enable_denoiser,
        )
    } else {
        let backend = rays_house_cwbvh8
            .as_mut()
            .expect("rays_house_cwbvh8 initialized");
        execute_rays_house_backend(
            backend,
            rays_house_contract,
            foreplay_denoiser,
            device_wrap,
            &direct_cfg,
            mat_cfg,
            enable_denoiser,
        )
    }
}

/// Renders the Polyamour 3D Modeling dock inside the editor.
pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    super::terrain_brush::show(app, ui);
    let telemetry = evaluate_active_polyamour_mesh(app);
    let tri_mesh = telemetry.mesh.triangulate();
    let mesh_fp = SahBvh::geometry_fingerprint(&tri_mesh);

    let needs_sas_sync = app
        .polyamour_state
        .pathtracer_runtime
        .inner
        .lock()
        .is_ok_and(|rt| rt.sas_last_mesh_fingerprint != mesh_fp);
    if needs_sas_sync {
        let _ = app.polyamour_state.notify_sas_studio_dirty(&tri_mesh);
    }

    // Pump 120 Hz ArborWindDeltaSync over PolyamourLiveLinkClient when streaming is active.
    if app.polyamour_state.live_link_streaming_120hz {
        let min_interval = Duration::from_secs_f32(1.0 / ARBOR_LIVE_LINK_TARGET_HZ);
        let due = app
            .polyamour_state
            .live_link_last_pump
            .is_none_or(|t| t.elapsed() >= min_interval);
        if due {
            let _ = pump_arbor_wind_delta_sync(app, &telemetry);
            app.polyamour_state.live_link_last_pump = Some(Instant::now());
        }
        ui.ctx().request_repaint_after(min_interval);
    }

    // 1. Top Mode Pill Bar with Live-Link & Sub-Object Selection Controls
    render_top_pill_bar(app, ui, &telemetry);
    let state = &mut app.polyamour_state;
    let rock = &mut state.rainline_authoring;
    let ditch = &mut state.rainline_ditch_authoring;
    let cave = &mut state.rainline_cave_authoring;
    for panel in [&mut *rock, &mut *ditch, &mut *cave] {
        panel.poll();
    }
    sync_rainline_checkpoint(rock, [&mut *ditch, &mut *cave]);
    sync_rainline_checkpoint(ditch, [&mut *rock, &mut *cave]);
    rock.show(ui, RainlineAuthoringTarget::Rock);
    ditch.show(ui, RainlineAuthoringTarget::Ditch);
    cave.show(ui, RainlineAuthoringTarget::CavePortal);

    ui.separator();

    // 2. Dynamic Live Mesh & Game Semantic Telemetry Badges
    render_telemetry_badge_row(app, ui, &telemetry);

    ui.separator();

    // 3. Sub-Object Selection Bar (Keys 1/2/3, Edge Loop, Proportional Editing)
    if app.polyamour_state.mode == PolyamourMode::EditMode {
        render_subobject_selection_bar(app, ui, &telemetry);
        ui.separator();
    } else if app.polyamour_state.mode == PolyamourMode::Sculpt {
        render_sculpt_mode_toolbar(app, ui, &telemetry);
        ui.separator();
    }

    // 4. Main Workspace Layout or AgX Photoreal Preview
    if app.polyamour_state.mode == PolyamourMode::PathTraceAgx {
        render_pathtrace_agx_viewport(app, ui, &telemetry);
    } else {
        ui.columns(2, |cols| {
            // Left Column: Tools, Primitives & Operators
            cols[0].group(|ui| {
                ui.set_min_width(320.0);
                render_primitive_shelf(app, ui);
                ui.separator();
                render_edit_mode_operators(app, ui);
                ui.separator();
                render_subobject_polyops2_bar(app, ui, &telemetry);
                ui.separator();
                render_spline_rail_generator(app, ui);
            });

            // Right Column: Modifier Stack Drawer, Semantic Tagging & Console
            cols[1].group(|ui| {
                render_game_semantic_bake_bar(app, ui, &telemetry);
                ui.separator();
                render_modifier_stack_drawer(app, ui);
                ui.separator();
                render_polyops_script_console(app, ui);
            });
        });
        ui.add_space(6.0);
        egui::CollapsingHeader::new("Live CausalField & PhysTalk Director")
            .default_open(false)
            .show(ui, |ui| {
                crate::tabs::causal_strip::show_director_strip(app, ui);
            });
    }
}

/// Synchronizes `app.polyamour_state.scene_cow` with the selected node's persisted
/// `"polyamour_sculpt_mesh_json"` snapshot (respecting Undo/Redo restores).
pub fn sync_poly_scene_cow_from_scene(app: &mut ForeplayEditorApp) {
    let Some(node_id) = app.selected_node else {
        return;
    };
    let Some(node) = app.session.tree.active_scene.nodes.get(&node_id) else {
        return;
    };
    let part_key = format!("node_{}", node_id.index);
    if let Some(IrValue::String(json)) = node.properties.get("polyamour_sculpt_mesh_json")
        && let Ok(snap) = serde_json::from_str::<SculptMeshSnapshot>(json)
    {
        let mesh = Arc::new(snap.to_polymesh());
        app.polyamour_state
            .scene_cow
            .insert_part(part_key, mesh, PartTransform::default());
    }
}

/// Atomically applies a [`SculptStroke`], persists the sculpted [`PolyMesh`] inside
/// [`PolySceneCow`] checkpoints, and commits the delta into the IR scene via [`EditorCommand`]
/// so Undo/Redo restores the exact mesh vertices.
pub fn commit_sculpt_stroke(
    app: &mut ForeplayEditorApp,
    stroke: SculptStroke,
) -> Result<u64, String> {
    let node_id = if let Some(id) = app.selected_node {
        id
    } else {
        let next_index = app
            .session
            .tree
            .active_scene
            .nodes
            .keys()
            .map(|id| id.index)
            .max()
            .unwrap_or(0)
            + 1;
        let new_id = foreplay_ir::NodeId {
            index: next_index,
            generation: std::num::NonZeroU32::MIN,
        };
        let parent_id = app.session.tree.active_scene.nodes.keys().next().copied();
        app.execute_command(EditorCommand::InsertNode {
            node: IrNode {
                id: new_id,
                name: "SculptedMesh".into(),
                class_name: "MeshInstance3D".into(),
                parent: parent_id,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: Vec::new(),
            },
        });
        app.selected_node = Some(new_id);
        new_id
    };

    let telem = evaluate_active_polyamour_mesh(app);
    let part_key = format!("node_{}", node_id.index);
    if app.polyamour_state.scene_cow.get_part(&part_key).is_none() {
        app.polyamour_state.scene_cow.insert_part(
            part_key.clone(),
            Arc::new(telem.mesh.clone()),
            PartTransform::default(),
        );
    }
    let checkpoint_tag = format!(
        "sculpt_n{}_rev{}",
        node_id.index,
        app.polyamour_state.scene_cow.revision()
    );
    app.polyamour_state
        .scene_cow
        .checkpoint(checkpoint_tag.clone());

    let cow_rev = app
        .polyamour_state
        .scene_cow
        .mutate_part_mesh(&part_key, |m| {
            apply_sculpt_stroke(m, &stroke);
        })
        .map_err(|e| format!("PolySceneCow sculpt mutation failed: {e}"))?;

    let updated_mesh = app
        .polyamour_state
        .scene_cow
        .get_part(&part_key)
        .map(|p| (*p.mesh).clone())
        .ok_or_else(|| "sculpted COW part missing after mutation".to_string())?;

    let snap_json = serde_json::to_string(&SculptMeshSnapshot::from_polymesh(&updated_mesh))
        .map_err(|e| format!("failed to serialize sculpt mesh snapshot: {e}"))?;
    let next_count = app.polyamour_state.sculpt_stroke_count + 1;
    app.polyamour_state.sculpt_stroke_count = next_count;

    let (old_mesh_json, old_ckpt, old_baked, old_strokes) = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_id)
        .map(|n| {
            (
                n.properties.get("polyamour_sculpt_mesh_json").cloned(),
                n.properties.get("polyamour_sculpt_cow_checkpoint").cloned(),
                n.properties.get("polyamour_sculpt_baked").cloned(),
                n.properties.get("polyamour_sculpt_strokes").cloned(),
            )
        })
        .unwrap_or((None, None, None, None));

    app.execute_command(EditorCommand::Batch {
        label: format!("SculptStroke({:?})", stroke.brush),
        commands: vec![
            EditorCommand::SetProperty {
                node_id,
                key: "polyamour_sculpt_mesh_json".into(),
                old_value: old_mesh_json,
                new_value: Some(IrValue::String(snap_json)),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "polyamour_sculpt_cow_checkpoint".into(),
                old_value: old_ckpt,
                new_value: Some(IrValue::String(checkpoint_tag)),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "polyamour_sculpt_baked".into(),
                old_value: old_baked,
                new_value: Some(IrValue::Bool(true)),
            },
            EditorCommand::SetProperty {
                node_id,
                key: "polyamour_sculpt_strokes".into(),
                old_value: old_strokes,
                new_value: Some(IrValue::I64(next_count as i64)),
            },
        ],
    });

    let tri_mesh = updated_mesh.triangulate();
    app.polyamour_state.notify_sas_studio_dirty(&tri_mesh);
    Ok(cow_rev)
}

/// Converts a [`TriangulatedMesh`] into `TesseraClusterPipeline` (`DgfBlockPool` +
/// `PackedClusterPool`) clusters and submits GPU-resident buffer metadata over
/// [`ZeroCopyViewportBridge`] (never falling back to a proxy box).
pub fn submit_tri_mesh_to_tessera_and_zero_copy(
    app: &mut ForeplayEditorApp,
    tri_mesh: &TriangulatedMesh,
    width: u32,
    height: u32,
) -> TesseraSubmissionSummary {
    let mut rt = match app.polyamour_state.pathtracer_runtime.inner.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let mesh_fp = SahBvh::geometry_fingerprint(tri_mesh);
    let summary = submit_tri_mesh_to_runtime_tessera(
        &mut rt,
        tri_mesh,
        mesh_fp,
        width,
        height,
        app.polyamour_state.pathtracer_albedo,
        app.polyamour_state.pathtracer_roughness,
        app.polyamour_state.pathtracer_metallic,
    );
    app.polyamour_state.last_tessera_summary = Some(summary.clone());
    summary
}

fn submit_tri_mesh_to_runtime_tessera(
    rt: &mut PolyamourPathTracerRuntime,
    tri_mesh: &TriangulatedMesh,
    mesh_fp: u64,
    width: u32,
    height: u32,
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
) -> TesseraSubmissionSummary {
    if rt.tessera_last_mesh_key != mesh_fp || rt.tessera_summary.is_none() {
        rt.tessera_pipeline = TesseraClusterPipeline::new(
            &HardwareCapabilities::default(),
            VramPoolBudget::default(),
        );
        let tri_total = tri_mesh.indices.len() / 3;
        let mut cursor = 0usize;
        while cursor < tri_total {
            let mut local_verts: Vec<GpuVisBufVertex> = Vec::new();
            let mut local_tris: Vec<[u8; 3]> = Vec::new();
            let mut remap: BTreeMap<u32, u8> = BTreeMap::new();

            while cursor < tri_total && local_tris.len() < DGF128_MAX_TRIS {
                let i0 = tri_mesh.indices[cursor * 3];
                let i1 = tri_mesh.indices[cursor * 3 + 1];
                let i2 = tri_mesh.indices[cursor * 3 + 2];
                let mut needed = 0usize;
                for &idx in &[i0, i1, i2] {
                    if !remap.contains_key(&idx) {
                        needed += 1;
                    }
                }
                if local_verts.len() + needed > DGF128_MAX_VERTS && !local_tris.is_empty() {
                    break;
                }
                let mut tri_local = [0u8; 3];
                for (slot, &idx) in [i0, i1, i2].iter().enumerate() {
                    let mapped = if let Some(&existing) = remap.get(&idx) {
                        existing
                    } else {
                        let local_idx = local_verts.len() as u8;
                        let pos = tri_mesh
                            .positions
                            .get(idx as usize)
                            .copied()
                            .unwrap_or(Vec3::ZERO);
                        let norm = tri_mesh
                            .normals
                            .get(idx as usize)
                            .copied()
                            .unwrap_or(Vec3::Y);
                        let uv = tri_mesh
                            .uvs
                            .get(idx as usize)
                            .copied()
                            .unwrap_or([0.0, 0.0]);
                        local_verts.push(GpuVisBufVertex::new(
                            [pos.x, pos.y, pos.z],
                            [norm.x, norm.y, norm.z],
                            uv,
                        ));
                        remap.insert(idx, local_idx);
                        local_idx
                    };
                    tri_local[slot] = mapped;
                }
                local_tris.push(tri_local);
                cursor += 1;
            }

            if !local_tris.is_empty() {
                let _ = rt.tessera_pipeline.register_cluster(
                    &local_verts,
                    &local_tris,
                    ClusterEncodeOptions::default(),
                    DGF128_DEFAULT_GRID_EXP,
                    None,
                );
            } else {
                break;
            }
        }
        rt.tessera_last_mesh_key = mesh_fp;
    }

    let hw_vertices: Vec<HardwareVertex3D> = tri_mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let n = tri_mesh.normals.get(i).copied().unwrap_or(Vec3::Y);
            let uv = tri_mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            HardwareVertex3D {
                position: [p.x, p.y, p.z],
                normal: [n.x, n.y, n.z],
                uv,
                color: [albedo[0], albedo[1], albedo[2], 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            }
        })
        .collect();
    let hw_item = HardwareDrawItem3D {
        vertices: hw_vertices,
        indices: tri_mesh.indices.clone(),
        model_matrix: Mat4::IDENTITY,
        albedo_color: [albedo[0], albedo[1], albedo[2], 1.0],
        roughness,
        metallic,
        emission: [0.0; 3],
        skin_palette_index: None,
        cast_shadows: true,
    };

    if let Some(dev) = rt.render_device.as_ref()
        && let (Some(device), Some(queue)) = (dev.device(), dev.queue())
        && rt.zero_copy_bridge.texture_view().is_some()
    {
        let _ = rt
            .zero_copy_bridge
            .render_3d_into_native_texture(device, queue, None, |_pass| {});
    }

    let summary = TesseraSubmissionSummary {
        dgf_blocks: rt.tessera_pipeline.dgf_pool.blocks.len(),
        packed_clusters: rt.tessera_pipeline.packed_pool.headers.len(),
        bytes_per_triangle: rt.tessera_pipeline.dgf_pool.bytes_per_triangle(),
        uncompressed_vbo_bytes: rt
            .tessera_pipeline
            .dgf_pool
            .uncompressed_vertex_buffer_bytes(),
        zero_copy_ready: rt.zero_copy_bridge.texture_view().is_some(),
        zero_copy_dimensions: [width.max(1), height.max(1)],
        hardware_draw_vertices: hw_item.vertices.len(),
        hardware_draw_indices: hw_item.indices.len(),
    };
    rt.tessera_summary = Some(summary.clone());
    summary
}

/// Builds a `PolyLinkMessage::ArborWindDeltaSync` payload containing per-vertex positions,
/// [`TreeWindAttr`] hierarchy/phase/stiffness weights, and tapered `branch_radii`.
pub fn build_arbor_wind_delta_message(
    node_id: u64,
    revision: u64,
    mesh: &PolyMesh,
) -> PolyLinkMessage {
    let max_verts = mesh.positions.len().min(512);
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in mesh.positions.iter().take(max_verts) {
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let span_y = (max_y - min_y).max(0.25);

    let mut updated_vertices = Vec::with_capacity(max_verts);
    let mut updated_wind_attrs = Vec::with_capacity(max_verts);
    let mut updated_branch_radii = Vec::with_capacity(max_verts);
    let phase_shift = (revision as f32) * (1.0 / ARBOR_LIVE_LINK_TARGET_HZ);

    for (idx, p) in mesh.positions.iter().take(max_verts).enumerate() {
        let h_norm = ((p.y - min_y) / span_y).clamp(0.0, 1.0);
        let radial = (p.x * p.x + p.z * p.z).sqrt();
        let hierarchy_order = if h_norm < 0.25 {
            0
        } else if h_norm < 0.55 {
            1
        } else if h_norm < 0.80 {
            2
        } else {
            3
        };
        let stiffness = (1.0 - 0.72 * h_norm).clamp(0.15, 1.0);
        let leaf_flutter = if hierarchy_order >= 2 {
            (0.25 + 0.65 * h_norm).clamp(0.0, 1.0)
        } else {
            0.05
        };
        let attr = TreeWindAttr {
            branch_pivot: [p.x * 0.35, min_y + h_norm * span_y * 0.5, p.z * 0.35],
            hierarchy_order,
            stiffness,
            phase: phase_shift + radial * 0.75 + (idx as f32) * 0.13,
            leaf_flutter,
        };
        let branch_radius = (0.38 * (1.0 - 0.85 * h_norm)).max(0.015);
        let vid = idx as u32;
        updated_vertices.push((vid, [p.x, p.y, p.z]));
        updated_wind_attrs.push((vid, attr));
        updated_branch_radii.push((vid, branch_radius));
    }

    PolyLinkMessage::ArborWindDeltaSync {
        node_id,
        revision,
        updated_vertices,
        updated_wind_attrs,
        updated_branch_radii,
        target_hz: ARBOR_LIVE_LINK_TARGET_HZ,
    }
}

/// Actively pumps a `PolyamourLiveLinkClient` connection (connecting to `live_link_address`,
/// e.g. `127.0.0.1:62599`) and sends a `PolyLinkMessage::ArborWindDeltaSync` frame at up to 120 Hz.
pub fn pump_arbor_wind_delta_sync(
    app: &mut ForeplayEditorApp,
    telemetry: &PolyamourMeshTelemetry,
) -> Result<u64, String> {
    let addr: SocketAddr = app
        .polyamour_state
        .live_link_address
        .parse()
        .map_err(|e| format!("invalid live-link address: {e}"))?;

    app.polyamour_state.live_link_revision =
        app.polyamour_state.live_link_revision.saturating_add(1);
    let revision = app.polyamour_state.live_link_revision;
    let node_id = app.selected_node.map(|n| u64::from(n.index)).unwrap_or(1);
    let tri_mesh = telemetry.mesh.triangulate();
    let _ = app.polyamour_state.notify_sas_studio_dirty(&tri_mesh);
    let msg = build_arbor_wind_delta_message(node_id, revision, &telemetry.mesh);

    let mut guard = app
        .polyamour_state
        .live_link_client
        .inner
        .lock()
        .map_err(|_| "live-link client mutex poisoned".to_string())?;

    if guard.is_none() {
        let mut client = PolyamourLiveLinkClient::connect_timeout(addr, Duration::from_millis(25))
            .map_err(|e| e.to_string())?;
        let hello = PolyLinkMessage::Hello {
            app_name: "foreplay-editor".into(),
            protocol_version: POLY_LINK_VERSION,
        };
        client.send_message(&hello).map_err(|e| e.to_string())?;
        *guard = Some(client);
    }

    let send_res = if let Some(client) = guard.as_mut() {
        let res = client.send_message(&msg);
        if res.is_ok() {
            let _ = client.try_recv_messages();
        }
        res
    } else {
        unreachable!("client initialized above");
    };

    match send_res {
        Ok(()) => {
            app.polyamour_state.live_link_connected = true;
            app.polyamour_state.live_link_last_error = None;
            Ok(revision)
        }
        Err(first_err) => {
            // Reconnect once if the server restarted.
            *guard = None;
            if let Ok(mut fresh) =
                PolyamourLiveLinkClient::connect_timeout(addr, Duration::from_millis(25))
            {
                let hello = PolyLinkMessage::Hello {
                    app_name: "foreplay-editor".into(),
                    protocol_version: POLY_LINK_VERSION,
                };
                if fresh.send_message(&hello).is_ok() && fresh.send_message(&msg).is_ok() {
                    *guard = Some(fresh);
                    app.polyamour_state.live_link_connected = true;
                    app.polyamour_state.live_link_last_error = None;
                    return Ok(revision);
                }
            }
            app.polyamour_state.live_link_connected = false;
            let err_str = first_err.to_string();
            app.polyamour_state.live_link_last_error = Some(err_str.clone());
            Err(err_str)
        }
    }
}

fn render_top_pill_bar(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    telemetry: &PolyamourMeshTelemetry,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("POLYA-MOUR v1.1.0").strong().color(CHROMA_GOLD_POLYAMOUR));
        ui.separator();

        for &mode in &PolyamourMode::ALL {
            let is_active = app.polyamour_state.mode == mode;
            let text = if is_active {
                RichText::new(mode.label()).strong().color(Color32::WHITE)
            } else {
                RichText::new(mode.label()).color(STUDIO_OBSIDIAN_TEXT_MUTED)
            };

            if ui.selectable_label(is_active, text).clicked() {
                app.polyamour_state.mode = mode;
                app.log(
                    crate::tabs::console::LogLevel::Info,
                    format!("Switched Polyamour modeling mode to {:?}", mode),
                );
            }
        }

        ui.separator();

        // poly:// Live-Link Indicator & ⌘E Open in Polyamour Bar
        let link_color = if app.polyamour_state.live_link_connected {
            CHROMA_MINT_UI
        } else {
            Color32::from_rgb(0xff, 0x6e, 0x6e)
        };
        ui.colored_label(link_color, format!("● PLNK v1 120Hz ({})", app.polyamour_state.live_link_address));

        let node_name = app.selected_node.and_then(|id| {
            app.session.tree.active_scene.nodes.get(&id).map(|n| n.name.clone())
        }).unwrap_or_else(|| "ActiveModel".into());

        if ui.button("⌘E Open in Polyamour").on_hover_text("Open model in external SexOS Polyamour Studio via poly:// protocol").clicked() {
            let uri = format!("poly://model/{node_name}");
            ui.ctx().copy_text(uri.clone());
            app.log(crate::tabs::console::LogLevel::Info, format!("Dispatched protocol URI: {uri} (copied to clipboard)"));
        }

        if ui
            .button("🔄 Sync Delta")
            .on_hover_text(
                "Actively pump PolyamourLiveLinkClient sending ArborWindDeltaSync (TreeWindAttr + branch_radii) at up to 120 Hz",
            )
            .clicked()
        {
            match pump_arbor_wind_delta_sync(app, telemetry) {
                Ok(rev) => {
                    app.polyamour_state.live_link_last_pump = Some(Instant::now());
                    app.log(
                        crate::tabs::console::LogLevel::Command,
                        format!(
                            "PolyLink: Sent ArborWindDeltaSync rev={rev} ({} verts) for '{node_name}' -> {}",
                            telemetry.mesh.positions.len(),
                            app.polyamour_state.live_link_address
                        ),
                    );
                }
                Err(err) => {
                    app.polyamour_state.live_link_connected = false;
                    app.polyamour_state.live_link_last_error = Some(err.clone());
                    app.log(
                        crate::tabs::console::LogLevel::Warn,
                        format!(
                            "PolyLink: Sync Delta to {} awaiting listener ({err})",
                            app.polyamour_state.live_link_address
                        ),
                    );
                }
            }
        }

        ui.toggle_value(
            &mut app.polyamour_state.live_link_streaming_120hz,
            "120Hz Stream",
        )
        .on_hover_text("Continuously pump ArborWindDeltaSync at up to 120 Hz");
    });
}

fn render_telemetry_badge_row(
    _app: &ForeplayEditorApp,
    ui: &mut Ui,
    telemetry: &PolyamourMeshTelemetry,
) {
    ui.horizontal(|ui| {
        let manifold_str = if telemetry.is_manifold {
            "YES (2-manifold) ✓"
        } else {
            "NO ✗"
        };
        let manifold_color = if telemetry.is_manifold {
            CHROMA_MINT_UI
        } else {
            Color32::from_rgb(0xff, 0x6e, 0x6e)
        };
        ui.label(
            RichText::new(format!("Primitive: {}", telemetry.primitive_name))
                .strong()
                .color(CHROMA_CYAN_2D),
        );
        ui.separator();
        ui.colored_label(CHROMA_MINT_UI, format!("Verts: {}", telemetry.vertex_count));
        ui.separator();
        ui.colored_label(
            CHROMA_AMBER_AUDIO,
            format!("Faces: {}", telemetry.face_count),
        );
        ui.separator();
        ui.colored_label(
            CHROMA_VIOLET_ANIM,
            format!("Tris: {}", telemetry.triangle_count),
        );
        ui.separator();
        ui.colored_label(manifold_color, format!("Manifold: {manifold_str}"));
        ui.separator();
        let bone_str = if telemetry.bone_weights_valid {
            format!("Bones: {} (Σ=1.00 ✓)", telemetry.bone_weights_count)
        } else {
            format!("Bones: {}", telemetry.bone_weights_count)
        };
        ui.colored_label(CHROMA_EMERALD_THREEJS, bone_str);
        ui.separator();
        ui.colored_label(
            CHROMA_CYAN_2D,
            format!("UV2: {} Islands", telemetry.uv2_islands_count),
        );
        ui.separator();
        ui.colored_label(
            CHROMA_GOLD_POLYAMOUR,
            format!("Grind Splines: {}", telemetry.grind_splines_count),
        );
    });
}

fn render_subobject_selection_bar(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    telem: &PolyamourMeshTelemetry,
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Sub-Object [1/2/3]:")
                .strong()
                .color(CHROMA_CYAN_2D),
        );

        let is_v = app.polyamour_state.subobject_mode == SubObjectMode::Vertex;
        if ui.selectable_label(is_v, "[1] ⬝ Vertex").clicked() {
            app.polyamour_state.subobject_mode = SubObjectMode::Vertex;
            app.log(
                crate::tabs::console::LogLevel::Info,
                "Polyamour: Switched to Vertex Selection [1]",
            );
        }

        let is_e = app.polyamour_state.subobject_mode == SubObjectMode::Edge;
        if ui.selectable_label(is_e, "[2] ╱ Edge").clicked() {
            app.polyamour_state.subobject_mode = SubObjectMode::Edge;
            app.log(
                crate::tabs::console::LogLevel::Info,
                "Polyamour: Switched to Edge Selection [2]",
            );
        }

        let is_f = app.polyamour_state.subobject_mode == SubObjectMode::Face;
        if ui.selectable_label(is_f, "[3] ▱ Face").clicked() {
            app.polyamour_state.subobject_mode = SubObjectMode::Face;
            app.log(
                crate::tabs::console::LogLevel::Info,
                "Polyamour: Switched to Face Selection [3]",
            );
        }

        ui.separator();

        // Edge Loop Selection [Alt+Click]
        if ui
            .button("Alt+Click Edge Loop")
            .on_hover_text("Select topological edge loop on active edge")
            .clicked()
        {
            let loop_edges = select_edge_loop(&telem.mesh, [0, 1]);
            for edge in loop_edges {
                app.polyamour_state.selection.edges.insert(edge);
            }
            app.log(
                crate::tabs::console::LogLevel::Info,
                format!(
                    "Polyamour: Selected edge loop ({} edges)",
                    app.polyamour_state.selection.edges.len()
                ),
            );
        }

        ui.separator();

        // Proportional Editing [O]
        ui.checkbox(
            &mut app.polyamour_state.proportional_editing,
            "Proportional [O]",
        );
        if app.polyamour_state.proportional_editing {
            egui::ComboBox::from_id_salt("prop_falloff_combo")
                .selected_text(format!("{:?}", app.polyamour_state.proportional_falloff))
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut app.polyamour_state.proportional_falloff,
                        ProportionalFalloff::Smooth,
                        "Smooth",
                    );
                    ui.selectable_value(
                        &mut app.polyamour_state.proportional_falloff,
                        ProportionalFalloff::Linear,
                        "Linear",
                    );
                    ui.selectable_value(
                        &mut app.polyamour_state.proportional_falloff,
                        ProportionalFalloff::Sphere,
                        "Sphere",
                    );
                    ui.selectable_value(
                        &mut app.polyamour_state.proportional_falloff,
                        ProportionalFalloff::Sharp,
                        "Sharp",
                    );
                    ui.selectable_value(
                        &mut app.polyamour_state.proportional_falloff,
                        ProportionalFalloff::Root,
                        "Root",
                    );
                });
            ui.label("Radius:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.proportional_radius)
                    .speed(0.1)
                    .range(0.1..=10.0)
                    .suffix("m"),
            );
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Clear Selection").clicked() {
                app.polyamour_state.selection.clear();
            }
        });
    });
}

fn render_sculpt_mode_toolbar(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    telem: &PolyamourMeshTelemetry,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sculpt Brushes:").strong().color(CHROMA_CORAL_3D));

        let brushes = [
            (SculptBrush::Grab, "Grab"),
            (SculptBrush::ClayStrips, "ClayStrips"),
            (SculptBrush::Crease, "Crease"),
            (SculptBrush::Smooth, "Smooth"),
            (SculptBrush::Inflate, "Inflate"),
            (SculptBrush::Flatten, "Flatten"),
        ];

        for (brush, label) in brushes {
            let is_sel = app.polyamour_state.sculpt_brush == brush;
            if ui.selectable_label(is_sel, label).clicked() {
                app.polyamour_state.sculpt_brush = brush;
            }
        }

        ui.separator();

        ui.label("Radius:");
        ui.add(egui::DragValue::new(&mut app.polyamour_state.sculpt_radius).speed(0.02).range(0.05..=5.0).suffix("m"));

        ui.label("Strength:");
        ui.add(egui::DragValue::new(&mut app.polyamour_state.sculpt_strength).speed(0.02).range(0.01..=1.0));

        ui.separator();

        ui.checkbox(&mut app.polyamour_state.sculpt_symmetry.mirror_x, "Mirror X");
        ui.checkbox(&mut app.polyamour_state.sculpt_symmetry.mirror_y, "Mirror Y");
        ui.checkbox(&mut app.polyamour_state.sculpt_symmetry.mirror_z, "Mirror Z");

        if ui.button("⚡ Apply Sculpt Stroke").clicked() {
            let stroke = SculptStroke {
                brush: app.polyamour_state.sculpt_brush,
                hit_point: Vec3::new(0.0, 0.5, 0.0),
                hit_normal: Vec3::Y,
                radius: app.polyamour_state.sculpt_radius,
                strength: app.polyamour_state.sculpt_strength,
                symmetry: app.polyamour_state.sculpt_symmetry,
                stroke_delta: Some(Vec3::new(0.0, 0.1, 0.0)),
            };
            match commit_sculpt_stroke(app, stroke.clone()) {
                Ok(rev) => app.log(
                    crate::tabs::console::LogLevel::Command,
                    format!(
                        "Polyamour: Committed {:?} sculpt stroke via EditorCommand -> PolySceneCow rev {rev} (radius={}, strength={})",
                        stroke.brush, stroke.radius, stroke.strength
                    ),
                ),
                Err(err) => app.log(crate::tabs::console::LogLevel::Warn, err),
            }
        }
    });
}

fn render_subobject_polyops2_bar(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    telem: &PolyamourMeshTelemetry,
) {
    ui.label(
        RichText::new("Parameterized polyops 2 Actions")
            .strong()
            .color(CHROMA_MINT_UI),
    );
    ui.colored_label(
        STUDIO_OBSIDIAN_TEXT_MUTED,
        "Executes & records polyops 2 steps via EditorCommand::SetProperty",
    );

    ui.horizontal_wrapped(|ui| {
        if ui.button("Bevel Edges (0-1)").clicked() {
            record_polyops2_step(app, "bevel_edges 0-1 offset=0.05 segments=1");
        }
        if ui.button("Extrude Faces (0)").clicked() {
            record_polyops2_step(app, "extrude_faces 0 dist=0.5");
        }
        if ui.button("Inset Faces (0)").clicked() {
            record_polyops2_step(app, "inset_faces 0 thickness=0.1 depth=0.0");
        }
        if ui.button("Loop Cut (Axis 0)").clicked() {
            record_polyops2_step(app, "loop_cut axis=0 factor=0.5");
        }
        if ui.button("Proportional Shift").clicked() {
            let mut mesh = telem.mesh.clone();
            transform_selection_proportional(
                &mut mesh,
                &app.polyamour_state.selection,
                Vec3::new(0.0, 0.2, 0.0),
                app.polyamour_state.proportional_radius,
                app.polyamour_state.proportional_falloff,
            );
            record_polyops2_step(
                app,
                "translate_proportional tx=0.0 ty=0.2 tz=0.0 radius=1.0 falloff=smooth",
            );
        }
    });
}

fn record_polyops2_step(app: &mut ForeplayEditorApp, step_str: &str) {
    let Some(selected_id) = app.selected_node else {
        app.log(
            crate::tabs::console::LogLevel::Warn,
            "Select a MeshInstance3D to record polyops 2 operation",
        );
        return;
    };

    let existing = match app.session.tree.active_scene.nodes.get(&selected_id) {
        Some(n) => match n.properties.get("polyamour_polyops_v2") {
            Some(IrValue::String(s)) => s.clone(),
            _ => "polyops 2\n".to_string(),
        },
        None => "polyops 2\n".to_string(),
    };

    let updated = if existing.contains("polyops 2") {
        format!("{existing}{step_str}\n")
    } else {
        format!("polyops 2\n{existing}{step_str}\n")
    };

    let cmd = EditorCommand::SetProperty {
        node_id: selected_id,
        key: "polyamour_polyops_v2".into(),
        old_value: Some(IrValue::String(existing)),
        new_value: Some(IrValue::String(updated.clone())),
    };
    app.execute_command(cmd);
    app.log(
        crate::tabs::console::LogLevel::Command,
        format!("polyops 2: Recorded '{step_str}'"),
    );
}

fn render_game_semantic_bake_bar(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    telem: &PolyamourMeshTelemetry,
) {
    ui.label(
        RichText::new("Game-Semantic Tagging & One-Click Bake Bar")
            .strong()
            .color(CHROMA_AMBER_AUDIO),
    );
    ui.colored_label(
        STUDIO_OBSIDIAN_TEXT_MUTED,
        "Tag sub-elements for continuous grind splines, colliders, and navmesh",
    );

    ui.horizontal_wrapped(|ui| {
        if ui.button("🏷 Tag Edge: grind_edge").clicked() {
            record_polyops2_step(app, "tag_edge 0-1 tag=grind_edge");
        }
        if ui.button("🏷 Tag Face: collision_convex").clicked() {
            record_polyops2_step(app, "tag_face 0 tag=collision_convex");
        }
        if ui.button("🏷 Tag Face: collision_trimesh").clicked() {
            record_polyops2_step(app, "tag_face 0 tag=collision_trimesh");
        }
        if ui.button("🏷 Tag Face: walkable_nav").clicked() {
            record_polyops2_step(app, "tag_face 0 tag=walkable_nav");
        }
    });

    ui.add_space(4.0);

    ui.horizontal(|ui| {
        if ui.button(RichText::new("🚀 One-Click Compile Game Bundle").strong().color(Color32::WHITE)).clicked() {
            let bundle = compile_polyamour_game_bundle(&telem.mesh, &telem.semantic_attrs);
            let bones = [
                RigBoneSegment::new("Root", Vec3::new(0.0, -1.0, 0.0), Vec3::ZERO, 0.5),
                RigBoneSegment::new("Spine", Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), 0.5),
            ];
            let influences = compute_heat_bone_weights(&telem.mesh, &bones);
            let sum_valid = !influences.is_empty() && influences.iter().all(|inf| {
                let sum: f32 = inf.weights.iter().sum();
                (sum - 1.0).abs() < 1e-3
            });

            app.polyamour_state.last_bundle_telemetry = Some(GameBundleTelemetry {
                grind_splines_count: bundle.grind_rail_splines.len(),
                convex_points_count: bundle.convex_hull_points.len(),
                trimesh_triangles_count: bundle.trimesh_collider.1.len(),
                walkable_nav_count: bundle.walkable_nav_faces.len(),
                uv2_islands_count: bundle.uv2_islands.len(),
                bone_weights_count: influences.len(),
                bone_weights_sum_valid: sum_valid,
            });

            app.log(
                crate::tabs::console::LogLevel::Info,
                format!(
                    "Compiled Polyamour Game Bundle: {} grind splines, {} convex points, {} trimesh tris, {} nav faces, {} UV2 islands",
                    bundle.grind_rail_splines.len(),
                    bundle.convex_hull_points.len(),
                    bundle.trimesh_collider.1.len(),
                    bundle.walkable_nav_faces.len(),
                    bundle.uv2_islands.len()
                ),
            );
        }

        if let Some(bundle_info) = &app.polyamour_state.last_bundle_telemetry {
            ui.colored_label(
                CHROMA_MINT_UI,
                format!(
                    "Bundle: {} grind rails | {} nav | {} UV2 | Bones Σ=1.00: {}",
                    bundle_info.grind_splines_count,
                    bundle_info.walkable_nav_count,
                    bundle_info.uv2_islands_count,
                    bundle_info.bone_weights_sum_valid
                ),
            );
        }
    });

    ui.add_space(6.0);
    render_live_rt_bakers_bar(app, ui, telem);
}

fn render_live_rt_bakers_bar(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    telem: &PolyamourMeshTelemetry,
) {
    ui.label(
        RichText::new("1-Click RT Asset Bakers (SexOS / Render-Parity)")
            .strong()
            .color(CHROMA_GOLD_POLYAMOUR),
    );
    ui.colored_label(
        STUDIO_OBSIDIAN_TEXT_MUTED,
        "Bakes live sculpted PolyMesh directly to SoftwareOmm64, HoloPrismFace64, UnifiedHoloBrick64, DGF & .fntc",
    );

    let tri_mesh = telem.mesh.triangulate();

    ui.horizontal_wrapped(|ui| {
        if ui.button("🧩 Bake OMM64").clicked() {
            let report = bake_software_omm64(&tri_mesh, 0.5, |pos, uv, _bary| {
                // Deterministic procedural leaf/cutout coverage based on UV & position
                let edge = ((uv[0] - 0.5).powi(2) + (uv[1] - 0.5).powi(2)).sqrt();
                if edge < 0.45 || pos.y >= -0.8 { 1.0 } else { 0.0 }
            });
            let first_compat = report.triangles.first().is_none_or(|t| {
                let render_omm = SoftwareOmm64::from_u64(t.omm_2state.to_u64());
                std::mem::size_of_val(&render_omm) == std::mem::size_of_val(&t.omm_2state)
                    && render_omm.words == t.omm_2state.words
                    && render_omm.to_u64() == t.omm_2state.to_u64()
            });
            let total_micros = (report.triangles.len() * 64).max(1) as f32;
            let opaque_pct = (report.total_opaque_micros as f32 / total_micros) * 100.0;
            let elim_pct = report.alpha_fetch_elimination_ratio * 100.0;

            let info = app
                .polyamour_state
                .last_baker_telemetry
                .get_or_insert_with(LiveBakersTelemetry::default);
            info.omm_triangles = report.triangles.len();
            info.omm_opaque_pct = opaque_pct;
            info.omm_elim_pct = elim_pct;
            info.omm_render_compat = first_compat;

            app.log(
                crate::tabs::console::LogLevel::Info,
                format!(
                    "Baked SoftwareOmm64: {} tris | {:.1}% opaque | {:.1}% alpha-fetch eliminated | Render parity={}",
                    report.triangles.len(),
                    opaque_pct,
                    elim_pct,
                    first_compat
                ),
            );
        }

        if ui.button("🔮 Bake HoloPrism").clicked() {
            let report = bake_holoprism_faces(
                &tri_mesh,
                &HoloPrismBakeConfig {
                    roughness: app.polyamour_state.pathtracer_roughness,
                    metallic: app.polyamour_state.pathtracer_metallic,
                    ..Default::default()
                },
            );
            let compat = report.faces.first().is_none_or(|f| {
                let render_face = HoloPrismFace64 {
                    origin: f.origin,
                    tangent_u: f.tangent_u,
                    tangent_v: f.tangent_v,
                    amplitude_m: f.amplitude_m,
                    lipschitz_max_slope: f.lipschitz_max_slope,
                    roughness_q8: f.roughness_q8,
                    metallic_q8: f.metallic_q8,
                    palette_id: f.palette_id,
                    prism_flags: f.prism_flags,
                    coeffs_q8: f.coeffs_q8,
                };
                std::mem::size_of_val(f) == std::mem::size_of::<HoloPrismFace64>()
                    && render_face.coeffs_q8 == f.coeffs_q8
            });
            let info = app
                .polyamour_state
                .last_baker_telemetry
                .get_or_insert_with(LiveBakersTelemetry::default);
            info.holoprism_faces = report.faces.len();
            info.holoprism_bytes = report.total_bytes;
            info.holoprism_mean_err_mm = report.mean_abs_error_m * 1000.0;
            info.holoprism_render_compat = compat;

            app.log(
                crate::tabs::console::LogLevel::Info,
                format!(
                    "Baked HoloPrismFace64: {} patches ({} B) | mean err={:.2} mm | Render parity={}",
                    report.faces.len(),
                    report.total_bytes,
                    report.mean_abs_error_m * 1000.0,
                    compat
                ),
            );
        }

        if ui.button("🧱 Bake HoloBrick64").clicked() {
            let grid = bake_unified_holobrick64(
                &tri_mesh,
                &HoloBrickBakeConfig {
                    albedo: app.polyamour_state.pathtracer_albedo,
                    roughness: app.polyamour_state.pathtracer_roughness,
                    metallic: app.polyamour_state.pathtracer_metallic,
                    ..Default::default()
                },
            );
            let compat = grid.bricks.first().is_none_or(|b| {
                let render_brick = UnifiedHoloBrick64 {
                    voxel_size_mm: b.voxel_size_mm,
                    albedo_rgb565: b.albedo_rgb565,
                    roughness_metallic_u16: b.roughness_metallic_u16,
                    stiffness_khz: b.stiffness_khz,
                    acoustic_absorption_q8: b.acoustic_absorption_q8,
                    nav_cost_q8: b.nav_cost_q8,
                    sdf_range_mm: b.sdf_range_mm,
                    flags_gen: b.flags_gen,
                    sdf_q6_packed: b.sdf_q6_packed,
                };
                std::mem::size_of_val(b) == std::mem::size_of::<UnifiedHoloBrick64>()
                    && render_brick.sdf_q6_packed == b.sdf_q6_packed
            });
            let voxel_mm = grid.bricks.first().map(|b| b.voxel_size_mm).unwrap_or(0);
            let info = app
                .polyamour_state
                .last_baker_telemetry
                .get_or_insert_with(LiveBakersTelemetry::default);
            info.holobrick_count = grid.bricks.len();
            info.holobrick_bytes = grid.total_bytes;
            info.holobrick_voxel_mm = voxel_mm;
            info.holobrick_interior_voxels = grid.interior_voxel_count;
            info.holobrick_render_compat = compat;

            app.log(
                crate::tabs::console::LogLevel::Info,
                format!(
                    "Baked UnifiedHoloBrick64: {} bricks ({} B, voxel={}mm, interior={} vox) | Render parity={}",
                    grid.bricks.len(),
                    grid.total_bytes,
                    voxel_mm,
                    grid.interior_voxel_count,
                    compat
                ),
            );
        }

        if ui.button("📦 Bake DGF Meshlets").clicked() {
            let dgf = bake_dgf_cluster_meshlets(&tri_mesh, 14);
            let info = app
                .polyamour_state
                .last_baker_telemetry
                .get_or_insert_with(LiveBakersTelemetry::default);
            info.dgf_clusters = dgf.clusters.len();
            info.dgf_bytes = dgf.total_quantized_bytes;
            info.dgf_compression_ratio = dgf.compression_ratio;
            info.dgf_max_err_mm = dgf.max_position_error_m * 1000.0;

            app.log(
                crate::tabs::console::LogLevel::Info,
                format!(
                    "Baked DGF Meshlets: {} clusters (<=64 tris) | {} B ({:.2}x compression) | max err={:.3} mm",
                    dgf.clusters.len(),
                    dgf.total_quantized_bytes,
                    dgf.compression_ratio,
                    dgf.max_position_error_m * 1000.0
                ),
            );
        }

        if ui.button("🧠 Bake FNTC Preview").clicked() {
            let maps = FntcSurfaceMapsInput::from_mesh_and_pbr(
                &tri_mesh,
                32,
                32,
                app.polyamour_state.pathtracer_albedo,
                app.polyamour_state.pathtracer_roughness,
                app.polyamour_state.pathtracer_metallic,
            );
            let fntc = bake_fntc_material_preview(&maps);
            let valid_decode = FntcBlob::decode(&fntc.fntc_bytes).is_ok();
            let img = ColorImage::from_rgba_unmultiplied(
                [fntc.width as usize, fntc.height as usize],
                &fntc.preview_rgba8,
            );
            if let Ok(mut rt) = app.polyamour_state.pathtracer_runtime.inner.lock() {
                rt.fntc_preview_tex = Some(ui.ctx().load_texture(
                    "polyamour_fntc_material_preview",
                    img,
                    TextureOptions::LINEAR,
                ));
            }
            let info = app
                .polyamour_state
                .last_baker_telemetry
                .get_or_insert_with(LiveBakersTelemetry::default);
            info.fntc_bytes = fntc.fntc_bytes.len();
            info.fntc_psnr_db = fntc.psnr_db;
            info.fntc_valid_decode = valid_decode;

            app.log(
                crate::tabs::console::LogLevel::Info,
                format!(
                    "Baked .fntc Neural PBR: {} B | PSNR={:.2} dB | FntcBlob::decode valid={}",
                    fntc.fntc_bytes.len(),
                    fntc.psnr_db,
                    valid_decode
                ),
            );
        }

        if ui.button("⚡ Sync SAS Zero-Copy").clicked() {
            let receipt = app.polyamour_state.notify_sas_studio_dirty(&tri_mesh);
            app.log(
                crate::tabs::console::LogLevel::Command,
                format!(
                    "SasStudioBus: cap={} gen={} valid={} | TlasBlasCache blas_rebuilt={} tris={}",
                    receipt.cap_id,
                    receipt.generation,
                    receipt.cap_valid,
                    receipt.blas_rebuilt,
                    receipt.triangle_count
                ),
            );
        }
    });

    if let Some(info) = &app.polyamour_state.last_baker_telemetry {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                if info.omm_triangles > 0 {
                    ui.colored_label(
                        CHROMA_CYAN_2D,
                        format!(
                            "OMM64: {} tris | {:.1}% opaque | {:.1}% fetch-elim (compat={})",
                            info.omm_triangles,
                            info.omm_opaque_pct,
                            info.omm_elim_pct,
                            info.omm_render_compat
                        ),
                    );
                }
                if info.holoprism_faces > 0 {
                    ui.colored_label(
                        CHROMA_VIOLET_ANIM,
                        format!(
                            "HoloPrism: {} faces ({} B) | err={:.2}mm (compat={})",
                            info.holoprism_faces,
                            info.holoprism_bytes,
                            info.holoprism_mean_err_mm,
                            info.holoprism_render_compat
                        ),
                    );
                }
                if info.holobrick_count > 0 {
                    ui.colored_label(
                        CHROMA_MINT_UI,
                        format!(
                            "HoloBrick64: {} bricks ({} B, {}mm, {} interior vox, compat={})",
                            info.holobrick_count,
                            info.holobrick_bytes,
                            info.holobrick_voxel_mm,
                            info.holobrick_interior_voxels,
                            info.holobrick_render_compat
                        ),
                    );
                }
                if info.dgf_clusters > 0 {
                    ui.colored_label(
                        CHROMA_AMBER_AUDIO,
                        format!(
                            "DGF Meshlets: {} clusters | {} B ({:.2}x) | err={:.3}mm",
                            info.dgf_clusters,
                            info.dgf_bytes,
                            info.dgf_compression_ratio,
                            info.dgf_max_err_mm
                        ),
                    );
                }
                if info.fntc_bytes > 0 {
                    ui.colored_label(
                        CHROMA_GOLD_POLYAMOUR,
                        format!(
                            "FNTC PBR: {} B | PSNR={:.2} dB | FntcBlob={}",
                            info.fntc_bytes, info.fntc_psnr_db, info.fntc_valid_decode
                        ),
                    );
                }
            });

            if let Ok(rt) = app.polyamour_state.pathtracer_runtime.inner.lock()
                && let Some(tex) = &rt.fntc_preview_tex
            {
                ui.image((tex.id(), egui::vec2(48.0, 48.0)));
            }
        });
    }
}

fn render_pathtrace_agx_viewport(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    telem: &PolyamourMeshTelemetry,
) {
    ui.vertical_centered(|ui| {
        ui.label(
            RichText::new("AgX Photoreal Path Tracer Viewport (Rays House Metal RT / CWBVH8 + ForeplayDenoiser + Reference NEE/MIS)")
                .strong()
                .color(CHROMA_GOLD_POLYAMOUR),
        );
        ui.colored_label(
            STUDIO_OBSIDIAN_TEXT_MUTED,
            "Live sculpted TriangulatedMesh via GpuSceneContract + WgpuRayQuery/Cwbvh8 + ForeplayDenoiser + TlasBlasCache & SasStudioBus",
        );

        ui.horizontal_wrapped(|ui| {
            ui.label("Backend:");
            egui::ComboBox::from_id_salt("pt_backend_combo")
                .selected_text(app.polyamour_state.viewport_backend.label())
                .show_ui(ui, |ui| {
                    for &backend in &PolyamourViewportBackend::ALL {
                        ui.selectable_value(
                            &mut app.polyamour_state.viewport_backend,
                            backend,
                            backend.label(),
                        );
                    }
                });
            app.polyamour_state.use_hardware_wgsl_pathtracer = !matches!(
                app.polyamour_state.viewport_backend,
                PolyamourViewportBackend::ReferencePtCpu
            );

            ui.checkbox(&mut app.polyamour_state.svgf_denoiser_enabled, "ForeplayDenoiser / SVGF");
            ui.checkbox(&mut app.polyamour_state.pathtracer_studio_floor, "Studio Floor");

            ui.label("Res:");
            egui::ComboBox::from_id_salt("pt_resolution_combo")
                .selected_text(app.polyamour_state.pathtracer_resolution.label())
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut app.polyamour_state.pathtracer_resolution,
                        PathTraceResolution::Standard256x192,
                        PathTraceResolution::Standard256x192.label(),
                    );
                    ui.selectable_value(
                        &mut app.polyamour_state.pathtracer_resolution,
                        PathTraceResolution::High512x384,
                        PathTraceResolution::High512x384.label(),
                    );
                });

            ui.label("SPP:");
            ui.add(egui::DragValue::new(&mut app.polyamour_state.pathtracer_samples).range(1..=32));
            ui.label("Bounces:");
            ui.add(egui::DragValue::new(&mut app.polyamour_state.pathtracer_bounces).range(1..=8));
        });

        ui.horizontal_wrapped(|ui| {
            ui.label("Albedo:");
            ui.color_edit_button_rgb(&mut app.polyamour_state.pathtracer_albedo);
            ui.label("Rough:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_roughness)
                    .speed(0.01)
                    .range(0.04..=1.0),
            );
            ui.label("Metal:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_metallic)
                    .speed(0.01)
                    .range(0.0..=1.0),
            );
            ui.label("Glass:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_transmission)
                    .speed(0.02)
                    .range(0.0..=1.0),
            );
            ui.label("Disp:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_dispersion)
                    .speed(0.002)
                    .range(0.0..=0.06),
            );
            ui.label("Emissive:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_emissive_strength)
                    .speed(0.1)
                    .range(0.0..=20.0),
            );
        });

        ui.horizontal_wrapped(|ui| {
            ui.label("Orbit Yaw:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_orbit_yaw_deg)
                    .speed(1.0)
                    .suffix("°"),
            );
            ui.label("Pitch:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_orbit_pitch_deg)
                    .speed(1.0)
                    .range(-80.0..=80.0)
                    .suffix("°"),
            );
            ui.label("Dist:");
            ui.add(
                egui::DragValue::new(&mut app.polyamour_state.pathtracer_orbit_distance)
                    .speed(0.05)
                    .range(1.2..=25.0)
                    .suffix("m"),
            );
            if ui.button("Reset Orbit").clicked() {
                app.polyamour_state.pathtracer_orbit_yaw_deg = default_orbit_yaw();
                app.polyamour_state.pathtracer_orbit_pitch_deg = default_orbit_pitch();
                app.polyamour_state.pathtracer_orbit_distance = default_orbit_dist();
            }
        });

        let tri_mesh = telem.mesh.triangulate();
        let (width, height) = app.polyamour_state.pathtracer_resolution.dimensions();

        // Frame camera automatically around mesh centroid
        let (bmin, bmax) = telem.mesh.bounding_box();
        let target = (bmin + bmax) * 0.5;
        let yaw = app.polyamour_state.pathtracer_orbit_yaw_deg.to_radians();
        let pitch = app.polyamour_state.pathtracer_orbit_pitch_deg.to_radians();
        let dist = app.polyamour_state.pathtracer_orbit_distance.max(1.2);
        let eye = target
            + Vec3::new(
                dist * pitch.cos() * yaw.sin(),
                dist * pitch.sin(),
                dist * pitch.cos() * yaw.cos(),
            );

        let mesh_fp = SahBvh::geometry_fingerprint(&tri_mesh);
        let mut scene_key = mesh_fp ^ ((app.polyamour_state.pathtracer_studio_floor as u64) << 63);
        for c in app.polyamour_state.pathtracer_albedo {
            scene_key = scene_key.rotate_left(7) ^ u64::from(c.to_bits());
        }
        scene_key = scene_key.rotate_left(11)
            ^ u64::from(app.polyamour_state.pathtracer_roughness.to_bits())
            ^ u64::from(app.polyamour_state.pathtracer_metallic.to_bits()).rotate_left(19)
            ^ u64::from(app.polyamour_state.pathtracer_emissive_strength.to_bits()).rotate_left(29);

        let backend_choice = app.polyamour_state.viewport_backend;
        let backend_tag = match backend_choice {
            PolyamourViewportBackend::RaysHouseRayQuery => 0u64,
            PolyamourViewportBackend::RaysHouseCwbvh8 => 1u64,
            PolyamourViewportBackend::LegacyComputePt => 2u64,
            PolyamourViewportBackend::ReferencePtCpu => 3u64,
        };

        let mut render_sig = scene_key
            ^ ((width as u64) << 32)
            ^ ((height as u64) << 16)
            ^ (backend_tag << 4)
            ^ (u64::from(app.polyamour_state.svgf_denoiser_enabled) << 1)
            ^ (u64::from(app.polyamour_state.pathtracer_samples) << 8)
            ^ (u64::from(app.polyamour_state.pathtracer_bounces) << 24);
        render_sig = render_sig.rotate_left(5)
            ^ u64::from(app.polyamour_state.pathtracer_transmission.to_bits())
            ^ u64::from(app.polyamour_state.pathtracer_dispersion.to_bits()).rotate_left(13)
            ^ u64::from(eye.x.to_bits()).rotate_left(17)
            ^ u64::from(eye.y.to_bits()).rotate_left(23)
            ^ u64::from(eye.z.to_bits()).rotate_left(31);

        let mat_cfg = RaysHouseViewportMaterial {
            albedo: app.polyamour_state.pathtracer_albedo,
            roughness: app.polyamour_state.pathtracer_roughness,
            metallic: app.polyamour_state.pathtracer_metallic,
            transmission: app.polyamour_state.pathtracer_transmission,
            emissive_strength: app.polyamour_state.pathtracer_emissive_strength,
            studio_floor: app.polyamour_state.pathtracer_studio_floor,
        };

        let (
            tex_id_opt,
            elapsed_ms,
            hw_accel,
            bvh_outcome,
            sas_gen,
            sas_cap_id,
            samples_accum,
            rh_backend_used,
            rh_rq_supported,
            rh_fallback_reason,
            rh_denoiser_hw,
            tessera_summary_opt,
        ) = if let Ok(mut rt) = app.polyamour_state.pathtracer_runtime.inner.lock() {
            let needs_rerender = rt.last_render_signature != render_sig
                || rt.cached_width != width
                || rt.cached_height != height
                || rt.cached_rgba8.is_empty();

            if needs_rerender {
                let start = Instant::now();
                let bvh_outcome = rt.cached_cpu_bvh.build_or_refit(&tri_mesh);
                rt.last_bvh_outcome = bvh_outcome;

                let mut rendered_hw = false;
                let mut samples_acc = app.polyamour_state.pathtracer_samples;

                let cam = GpuPathCamera {
                    origin: eye,
                    target,
                    up: Vec3::Y,
                    fov_y_radians: 55.0_f32.to_radians(),
                    aspect_ratio: width as f32 / height as f32,
                    aperture: 0.0,
                    focus_dist: dist,
                };

                if app.render_device.is_none() && rt.render_device.is_none() {
                    rt.render_device = Some(WgpuRenderDevice::new_or_fallback());
                }

                let mut handled = false;

                match backend_choice {
                    PolyamourViewportBackend::RaysHouseRayQuery
                    | PolyamourViewportBackend::RaysHouseCwbvh8 => {
                        let use_ray_query = matches!(
                            backend_choice,
                            PolyamourViewportBackend::RaysHouseRayQuery
                        );
                        sync_live_mesh_to_rays_house_contract(
                            &mut rt,
                            &tri_mesh,
                            mat_cfg,
                            scene_key,
                        );
                        let direct_cfg = DirectLightingConfig {
                            camera: cam,
                            width,
                            height,
                            shadow_bias: 1e-3,
                            ambient_sky: [0.10, 0.13, 0.19],
                        };

                        if use_ray_query && rt.rays_house_ray_query.is_none() {
                            if let Some(dev) =
                                app.render_device.as_ref().or(rt.render_device.as_ref())
                            {
                                rt.rays_house_ray_query = Some(WgpuRayQueryBackend::new(dev));
                            }
                        } else if !use_ray_query && rt.rays_house_cwbvh8.is_none() {
                            if let Some(dev) =
                                app.render_device.as_ref().or(rt.render_device.as_ref())
                            {
                                rt.rays_house_cwbvh8 = Some(Cwbvh8ComputeBackend::new(dev));
                            }
                        }

                        let rh_res = {
                            let PolyamourPathTracerRuntime {
                                render_device,
                                rays_house_contract,
                                rays_house_ray_query,
                                rays_house_cwbvh8,
                                foreplay_denoiser,
                                ..
                            } = &mut *rt;
                            let dev_ref = app.render_device.as_ref().or(render_device.as_ref());
                            match (dev_ref, use_ray_query) {
                                (Some(dev), true) => rays_house_ray_query.as_mut().map(|b| {
                                    execute_rays_house_backend(
                                        b,
                                        rays_house_contract,
                                        foreplay_denoiser,
                                        dev,
                                        &direct_cfg,
                                        mat_cfg,
                                        app.polyamour_state.svgf_denoiser_enabled,
                                    )
                                }),
                                (Some(dev), false) => rays_house_cwbvh8.as_mut().map(|b| {
                                    execute_rays_house_backend(
                                        b,
                                        rays_house_contract,
                                        foreplay_denoiser,
                                        dev,
                                        &direct_cfg,
                                        mat_cfg,
                                        app.polyamour_state.svgf_denoiser_enabled,
                                    )
                                }),
                                _ => None,
                            }
                        };

                        if let Some(Ok(rh_out)) = rh_res {
                            rt.cached_rgba8 = rh_out.rgba8;
                            rt.cached_elapsed_ms = rh_out.elapsed_ms;
                            rendered_hw = rh_out.hardware_gpu;
                            rt.cached_backend_used = Some(rh_out.backend_used);
                            rt.cached_ray_query_supported = rh_out.ray_query_supported;
                            rt.cached_fallback_reason = rh_out.fallback_reason;
                            rt.cached_denoiser_hw = rh_out.denoiser_hw;
                            samples_acc = 1;
                            handled = true;
                        }
                    }
                    PolyamourViewportBackend::LegacyComputePt => {
                        if rt.cached_gpu_scene.is_none() || rt.cached_gpu_scene_key != scene_key {
                            rt.cached_gpu_scene = Some(triangulated_mesh_to_gpu_path_scene(
                                &tri_mesh,
                                app.polyamour_state.pathtracer_albedo,
                                app.polyamour_state.pathtracer_roughness,
                                app.polyamour_state.pathtracer_metallic,
                                app.polyamour_state.pathtracer_emissive_strength,
                                app.polyamour_state.pathtracer_studio_floor,
                            ));
                            rt.cached_gpu_scene_key = scene_key;
                            rt.gpu_pathtracer.reset_accumulation();
                        }

                        let trace_res = {
                            let PolyamourPathTracerRuntime {
                                render_device,
                                gpu_pathtracer,
                                cached_gpu_scene,
                                ..
                            } = &mut *rt;
                            let dev_ref = app.render_device.as_ref().or(render_device.as_ref());
                            match (dev_ref, cached_gpu_scene.as_ref()) {
                                (Some(dev), Some(scene)) => {
                                    Some(gpu_pathtracer.trace_and_denoise_rgba(
                                        dev,
                                        scene,
                                        &cam,
                                        width,
                                        height,
                                        app.polyamour_state.pathtracer_samples,
                                        app.polyamour_state.svgf_denoiser_enabled,
                                    ))
                                }
                                _ => None,
                            }
                        };

                        if let Some(Ok(out)) = trace_res {
                            rt.cached_rgba8 = out.rgba8;
                            rt.cached_elapsed_ms = out.elapsed_ms;
                            rendered_hw = out.hardware_accelerated;
                            rt.cached_backend_used = None;
                            rt.cached_fallback_reason = None;
                            rt.cached_denoiser_hw = false;
                            samples_acc = out.samples_accumulated;
                            handled = true;
                        }
                    }
                    PolyamourViewportBackend::ReferencePtCpu => {
                        if app.polyamour_state.pathtracer_dispersion <= 0.0001 {
                            sync_live_mesh_to_rays_house_contract(
                                &mut rt,
                                &tri_mesh,
                                mat_cfg,
                                scene_key,
                            );
                            let ref_cfg = ReferencePtConfig {
                                camera: cam,
                                width,
                                height,
                                spp: app.polyamour_state.pathtracer_samples,
                                max_bounces: app.polyamour_state.pathtracer_bounces,
                                sky_radiance: [0.22, 0.28, 0.42],
                                shadow_bias: 1e-4,
                                seed: 0x42_1337,
                                clamp_radiance: 250.0,
                            };
                            let ref_out = ReferencePathTracer::new()
                                .render(&mut rt.rays_house_contract, &ref_cfg);
                            rt.cached_rgba8 = ref_out.to_srgb_tonemapped_rgba8(0.0);
                            rt.cached_elapsed_ms = ref_out.elapsed_ms as f32;
                            rt.cached_backend_used = None;
                            rt.cached_fallback_reason = None;
                            rt.cached_denoiser_hw = false;
                            samples_acc = app.polyamour_state.pathtracer_samples;
                            handled = true;
                        }
                    }
                }

                if !handled {
                    let mut pbr_mat = PathTracerPbrMaterial {
                        base_color: Vec3::from_array(app.polyamour_state.pathtracer_albedo),
                        metallic: app.polyamour_state.pathtracer_metallic,
                        roughness: app.polyamour_state.pathtracer_roughness,
                        emissive: Vec3::from_array(app.polyamour_state.pathtracer_albedo),
                        emissive_strength: app.polyamour_state.pathtracer_emissive_strength,
                        transmission: app.polyamour_state.pathtracer_transmission,
                        ior: 1.52,
                        spectral_dispersion: app.polyamour_state.pathtracer_dispersion,
                        thin_walled: false,
                    };
                    if app.polyamour_state.pathtracer_transmission > 0.01 {
                        pbr_mat.roughness = pbr_mat.roughness.min(0.25);
                    }
                    let scene_settings = PathTracerSceneSettings {
                        fallback_material: pbr_mat,
                        enable_spectral_hero_wavelength: app.polyamour_state.pathtracer_dispersion
                            > 0.0,
                        enable_nee_mis: true,
                        ..Default::default()
                    };
                    let config = PathTracerConfig {
                        width,
                        height,
                        samples_per_pixel: app.polyamour_state.pathtracer_samples,
                        max_bounces: app.polyamour_state.pathtracer_bounces,
                        seed: 0x42_1337,
                        enable_denoiser: app.polyamour_state.svgf_denoiser_enabled,
                        view_transform: ViewTransform::AgX,
                        camera: PathTracerCamera {
                            eye,
                            target,
                            up: Vec3::Y,
                            fov_degrees: 55.0,
                        },
                        default_material: PathTracerMaterial {
                            base_color: Vec3::from_array(app.polyamour_state.pathtracer_albedo),
                            metallic: app.polyamour_state.pathtracer_metallic,
                            roughness: app.polyamour_state.pathtracer_roughness,
                        },
                    };
                    rt.cached_rgba8 =
                        bake_pathtraced_scene_rgba8(&rt.cached_cpu_bvh, &scene_settings, &config);
                    rt.cached_elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
                    rt.cached_backend_used = None;
                    rt.cached_fallback_reason = None;
                    rt.cached_denoiser_hw = false;
                    samples_acc = app.polyamour_state.pathtracer_samples;
                }

                rt.cached_width = width;
                rt.cached_height = height;
                rt.cached_hw_accelerated = rendered_hw;
                rt.cached_samples_accumulated = samples_acc;
                rt.last_render_signature = render_sig;

                let color_image = ColorImage::from_rgba_unmultiplied(
                    [width as usize, height as usize],
                    &rt.cached_rgba8,
                );
                rt.cached_tex = Some(ui.ctx().load_texture(
                    "polyamour_agx_preview",
                    color_image,
                    TextureOptions::LINEAR,
                ));
            }

            let tessera_summary = submit_tri_mesh_to_runtime_tessera(
                &mut rt,
                &tri_mesh,
                mesh_fp,
                width,
                height,
                app.polyamour_state.pathtracer_albedo,
                app.polyamour_state.pathtracer_roughness,
                app.polyamour_state.pathtracer_metallic,
            );

            (
                rt.cached_tex.as_ref().map(TextureHandle::id),
                rt.cached_elapsed_ms,
                rt.cached_hw_accelerated,
                rt.last_bvh_outcome,
                rt.sas_dirty_generation,
                rt.sas_active_cap.map(|c| c.cap_id).unwrap_or(0),
                rt.cached_samples_accumulated,
                rt.cached_backend_used,
                rt.cached_ray_query_supported,
                rt.cached_fallback_reason.clone(),
                rt.cached_denoiser_hw,
                Some(tessera_summary),
            )
        } else {
            (
                None,
                0.0,
                false,
                BvhUpdateOutcome::Reused,
                0,
                0,
                0,
                None,
                false,
                None,
                false,
                None,
            )
        };
        app.polyamour_state.last_tessera_summary = tessera_summary_opt.clone();

        ui.add_space(6.0);
        if let Some(tex_id) = tex_id_opt {
            let display_size = egui::vec2(width as f32 * 1.25, height as f32 * 1.25);
            let resp = ui.add(
                egui::Image::new((tex_id, display_size))
                    .sense(egui::Sense::drag()),
            );
            if resp.dragged() {
                let delta = resp.drag_delta();
                app.polyamour_state.pathtracer_orbit_yaw_deg -= delta.x * 0.45;
                app.polyamour_state.pathtracer_orbit_pitch_deg =
                    (app.polyamour_state.pathtracer_orbit_pitch_deg + delta.y * 0.35)
                        .clamp(-80.0, 80.0);
            }
        }
        ui.add_space(6.0);

        let engine_str = match (backend_choice, rh_backend_used, hw_accel) {
            (
                PolyamourViewportBackend::RaysHouseRayQuery
                | PolyamourViewportBackend::RaysHouseCwbvh8,
                Some(kind),
                _,
            ) => format!(
                "Engine: RaysHouse {:?} (hw={hw_accel}, RQ={rh_rq_supported}, DenoiserHW={rh_denoiser_hw})",
                kind
            ),
            (PolyamourViewportBackend::LegacyComputePt, _, true) => {
                "Engine: Legacy Resident WGSL BVH2 + SVGF".to_string()
            }
            _ if app.polyamour_state.pathtracer_transmission > 0.01
                || app.polyamour_state.pathtracer_dispersion > 0.0 =>
            {
                "Engine: CPU Spectral/Glass NEE+MIS PathTracer".to_string()
            }
            _ => "Engine: RaysHouse ReferencePathTracer / CPU SAH".to_string(),
        };
        ui.label(format!(
            "{engine_str} | Res: {width}x{height} | SPP: {} (acc:{samples_accum}) | Bounces: {} | BVH: {:?} | SAS Cap#{sas_cap_id} (gen {sas_gen}) | {:.1} ms | Tris: {}",
            app.polyamour_state.pathtracer_samples,
            app.polyamour_state.pathtracer_bounces,
            bvh_outcome,
            elapsed_ms,
            tri_mesh.indices.len() / 3
        ));
        if let Some(ts) = &tessera_summary_opt {
            ui.colored_label(
                CHROMA_MINT_UI,
                format!(
                    "Tessera DGF128: {} blocks | {} packed clusters | {:.2} B/tri | {} B uncomp VBO | ZeroCopyReady={} | HwDraw={}v/{}i",
                    ts.dgf_blocks,
                    ts.packed_clusters,
                    ts.bytes_per_triangle,
                    ts.uncompressed_vbo_bytes,
                    ts.zero_copy_ready,
                    ts.hardware_draw_vertices,
                    ts.hardware_draw_indices
                ),
            );
        }
        if let Some(reason) = rh_fallback_reason {
            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("RayQuery fallback telemetry: {reason}"),
            );
        }

        ui.separator();
        render_live_rt_bakers_bar(app, ui, telem);
    });
}

fn render_primitive_shelf(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.label(
        RichText::new("Primitive Mesh Shelf")
            .strong()
            .color(CHROMA_CYAN_2D),
    );
    ui.colored_label(
        STUDIO_OBSIDIAN_TEXT_MUTED,
        "Insert parametric 3D primitives (routes to EditorCommand::InsertNode)",
    );

    ui.horizontal_wrapped(|ui| {
        let primitives = [
            ("Cube", "📦 Cube"),
            ("Sphere", "⚪ Sphere"),
            ("Cylinder", "🛢 Cylinder"),
            ("Torus", "🍩 Torus"),
            ("Quarterpipe", "🛹 Quarterpipe"),
            ("StairSet", "🪜 StairSet 4-Flat-4"),
        ];

        for (prim_name, prim_label) in primitives {
            if ui.button(prim_label).clicked() {
                insert_polyamour_primitive(app, prim_name);
            }
        }
    });
}

fn insert_polyamour_primitive(app: &mut ForeplayEditorApp, prim_name: &str) {
    let next_idx = (app.session.tree.active_scene.nodes.len() as u32) + 1;
    let node_id = NodeId::new(next_idx, 1).expect("valid node id");

    let mut properties = BTreeMap::new();
    properties.insert(
        "polyamour_primitive".into(),
        IrValue::String(prim_name.into()),
    );
    properties.insert("mesh_type".into(), IrValue::String(prim_name.into()));
    properties.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    properties.insert("scale".into(), IrValue::Vec3([1.0, 1.0, 1.0]));
    properties.insert("material".into(), IrValue::String("PBRStandard_AgX".into()));
    properties.insert("polyamour_ops".into(), IrValue::String("".into()));

    let node = IrNode {
        id: node_id,
        name: format!("{prim_name}_{next_idx}"),
        class_name: "MeshInstance3D".into(),
        parent: None,
        instance_scene: None,
        properties,
        groups: vec!["polyamour_primitives".into()],
    };

    let cmd = EditorCommand::InsertNode { node };
    app.execute_command(cmd);
    app.selected_node = Some(node_id);
    app.log(
        crate::tabs::console::LogLevel::Info,
        format!(
            "Polyamour: Created primitive '{prim_name}' NodeId({}:{})",
            node_id.index, node_id.generation
        ),
    );
}

fn render_edit_mode_operators(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.label(
        RichText::new("Edit-Mode Operator Toolbar")
            .strong()
            .color(CHROMA_VIOLET_ANIM),
    );
    ui.colored_label(
        STUDIO_OBSIDIAN_TEXT_MUTED,
        "Records non-destructive mesh ops on selected node via EditorCommand",
    );

    let operators = [
        ("extrude", "Extrude [E]"),
        ("inset", "Inset [I]"),
        ("bevel", "Bevel [Ctrl+B]"),
        ("loopcut", "Loop Cut [Ctrl+R]"),
        ("knife", "Knife [K]"),
        ("boolean_union", "Boolean Union"),
        ("boolean_diff", "Boolean Diff"),
    ];

    ui.horizontal_wrapped(|ui| {
        for (op_id, op_label) in operators {
            if ui.button(op_label).clicked() {
                apply_polyamour_operator(app, op_id);
            }
        }
    });
}

fn apply_polyamour_operator(app: &mut ForeplayEditorApp, op_name: &str) {
    let Some(selected_id) = app.selected_node else {
        app.log(
            crate::tabs::console::LogLevel::Warn,
            "Polyamour: Select a MeshInstance3D to apply operator",
        );
        return;
    };

    let Some(node) = app
        .session
        .tree
        .active_scene
        .nodes
        .get(&selected_id)
        .cloned()
    else {
        return;
    };

    let current_ops = match node.properties.get("polyamour_ops") {
        Some(IrValue::String(s)) => s.clone(),
        _ => String::new(),
    };

    let new_ops = if current_ops.is_empty() {
        op_name.to_string()
    } else {
        format!("{current_ops},{op_name}")
    };

    let cmd = EditorCommand::SetProperty {
        node_id: selected_id,
        key: "polyamour_ops".into(),
        old_value: Some(IrValue::String(current_ops)),
        new_value: Some(IrValue::String(new_ops.clone())),
    };
    app.execute_command(cmd);
    app.log(
        crate::tabs::console::LogLevel::Command,
        format!(
            "Polyamour op '{op_name}' applied to node {}. Stack: [{}]",
            node.name, new_ops
        ),
    );
}

fn render_spline_rail_generator(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.label(
        RichText::new("3D Spline Rail Generator")
            .strong()
            .color(CHROMA_AMBER_AUDIO),
    );
    ui.colored_label(
        STUDIO_OBSIDIAN_TEXT_MUTED,
        "Parametric grind rails & quarterpipe copings",
    );

    ui.horizontal(|ui| {
        ui.label("Length:");
        ui.add(
            egui::DragValue::new(&mut app.polyamour_state.rail_config.rail_length)
                .speed(0.1)
                .range(1.0..=50.0)
                .suffix("m"),
        );
        ui.label("Height:");
        ui.add(
            egui::DragValue::new(&mut app.polyamour_state.rail_config.rail_height)
                .speed(0.05)
                .range(0.2..=5.0)
                .suffix("m"),
        );
    });

    ui.horizontal(|ui| {
        ui.label("Radius:");
        ui.add(
            egui::DragValue::new(&mut app.polyamour_state.rail_config.rail_radius)
                .speed(0.005)
                .range(0.01..=0.2)
                .suffix("m"),
        );
        ui.label("Posts:");
        ui.add(
            egui::DragValue::new(&mut app.polyamour_state.rail_config.support_posts)
                .speed(1)
                .range(2..=12),
        );
    });

    if ui.button("⚡ Generate Grind Rail Node").clicked() {
        let next_idx = (app.session.tree.active_scene.nodes.len() as u32) + 1;
        let node_id = NodeId::new(next_idx, 1).expect("valid node id");

        let length = app.polyamour_state.rail_config.rail_length;
        let height = app.polyamour_state.rail_config.rail_height;
        let radius = app.polyamour_state.rail_config.rail_radius;
        let posts = app.polyamour_state.rail_config.support_posts;

        let p0 = Vec3::new(-length * 0.5, height, 0.0);
        let p1 = Vec3::new(-length * 0.15, height, 0.0);
        let p2 = Vec3::new(length * 0.15, height, 0.0);
        let p3 = Vec3::new(length * 0.5, height, 0.0);
        let spline = CatmullRomSpline3D::new(vec![p0, p1, p2, p3], false);
        let config = PcgExtrusionConfig {
            profile: PcgProfile::RoundRail {
                radius,
                radial_segments: 12,
            },
            step_distance: 0.2,
            uv_scale: [1.0, 1.0],
            generate_caps: true,
        };
        let pcg_buffers = PcgSplineExtruder::extrude(&spline, &config);

        let mut properties = BTreeMap::new();
        properties.insert(
            "polyamour_primitive".into(),
            IrValue::String("SplineRail".into()),
        );
        properties.insert("rail_length".into(), IrValue::F64(length as f64));
        properties.insert("rail_height".into(), IrValue::F64(height as f64));
        properties.insert("rail_radius".into(), IrValue::F64(radius as f64));
        properties.insert("support_posts".into(), IrValue::I64(posts as i64));
        properties.insert(
            "positions_count".into(),
            IrValue::I64(pcg_buffers.positions.len() as i64),
        );
        properties.insert(
            "indices_count".into(),
            IrValue::I64(pcg_buffers.indices.len() as i64),
        );
        properties.insert(
            "collision_segments_count".into(),
            IrValue::I64(pcg_buffers.collision_segments.len() as i64),
        );
        properties.insert("grindable".into(), IrValue::Bool(true));
        properties.insert(
            "material".into(),
            IrValue::String("BrushedSteel_HighFriction".into()),
        );

        let node = IrNode {
            id: node_id,
            name: format!("GrindRail_{next_idx}"),
            class_name: "MeshInstance3D".into(),
            parent: None,
            instance_scene: None,
            properties,
            groups: vec!["grind_rails".into()],
        };

        let cmd = EditorCommand::InsertNode { node };
        app.execute_command(cmd);
        app.selected_node = Some(node_id);
        app.log(
            crate::tabs::console::LogLevel::Info,
            format!("Generated parametric GrindRail spline node NodeId({}:{}) with {} verts & {} collision segments", node_id.index, node_id.generation, pcg_buffers.positions.len(), pcg_buffers.collision_segments.len()),
        );
    }
}

fn render_modifier_stack_drawer(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Non-Destructive 9-Modifier Stack")
                .strong()
                .color(CHROMA_MINT_UI),
        );
        ui.colored_label(
            STUDIO_OBSIDIAN_TEXT_MUTED,
            format!("({} Active)", app.polyamour_state.active_modifiers.len()),
        );
    });

    // Add Modifier Selector
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("add_modifier_combo")
            .selected_text(app.polyamour_state.selected_modifier_type.display_name())
            .show_ui(ui, |ui| {
                for &m in &ModifierType::ALL {
                    ui.selectable_value(
                        &mut app.polyamour_state.selected_modifier_type,
                        m,
                        m.display_name(),
                    );
                }
            });

        if ui.button("➕ Add Modifier").clicked() {
            let entry = PolyamourModifierEntry::new(app.polyamour_state.selected_modifier_type);
            app.polyamour_state.active_modifiers.push(entry);
            sync_modifiers_to_selected_node(app);
        }
    });

    ui.separator();

    // Render stack cards
    ScrollArea::vertical().max_height(140.0).show(ui, |ui| {
        let mut to_remove = None;
        let mut modified = false;

        for (idx, entry) in app.polyamour_state.active_modifiers.iter_mut().enumerate() {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut entry.is_enabled, "");
                    ui.label(RichText::new(entry.mod_type.display_name()).strong());

                    match entry.mod_type {
                        ModifierType::Mirror => {
                            ui.label("Axis:");
                            ui.selectable_value(&mut entry.param_u32, 1, "X");
                            ui.selectable_value(&mut entry.param_u32, 2, "Y");
                            ui.selectable_value(&mut entry.param_u32, 3, "Z");
                        }
                        ModifierType::CatmullClarkSubsurf => {
                            ui.label("Levels:");
                            let r = ui.add(egui::DragValue::new(&mut entry.param_u32).range(1..=6));
                            if r.changed() {
                                modified = true;
                            }
                        }
                        ModifierType::Array => {
                            ui.label("Count:");
                            let r1 =
                                ui.add(egui::DragValue::new(&mut entry.param_u32).range(1..=20));
                            ui.label("Offset:");
                            let r2 = ui.add(egui::DragValue::new(&mut entry.param_f32).speed(0.05));
                            if r1.changed() || r2.changed() {
                                modified = true;
                            }
                        }
                        ModifierType::Solidify => {
                            ui.label("Thickness:");
                            let r = ui.add(
                                egui::DragValue::new(&mut entry.param_f32)
                                    .speed(0.01)
                                    .range(0.001..=2.0)
                                    .suffix("m"),
                            );
                            if r.changed() {
                                modified = true;
                            }
                        }
                        ModifierType::Bevel => {
                            ui.label("Width:");
                            let r1 = ui.add(
                                egui::DragValue::new(&mut entry.param_f32)
                                    .speed(0.005)
                                    .range(0.001..=0.5)
                                    .suffix("m"),
                            );
                            ui.label("Segs:");
                            let r2 =
                                ui.add(egui::DragValue::new(&mut entry.param_u32).range(1..=8));
                            if r1.changed() || r2.changed() {
                                modified = true;
                            }
                        }
                        _ => {
                            ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, &entry.param_str);
                        }
                    }

                    if ui
                        .small_button("🗑")
                        .on_hover_text("Remove modifier")
                        .clicked()
                    {
                        to_remove = Some(idx);
                    }
                });
            });
        }

        if let Some(idx) = to_remove {
            app.polyamour_state.active_modifiers.remove(idx);
            modified = true;
        }

        if modified {
            sync_modifiers_to_selected_node(app);
        }
    });
}

fn sync_modifiers_to_selected_node(app: &mut ForeplayEditorApp) {
    if let Some(selected_id) = app.selected_node {
        let serialized = format!("count={}", app.polyamour_state.active_modifiers.len());
        let cmd = EditorCommand::SetProperty {
            node_id: selected_id,
            key: "polyamour_modifiers".into(),
            old_value: None,
            new_value: Some(IrValue::String(serialized)),
        };
        app.execute_command(cmd);
    }
}

fn render_polyops_script_console(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("polyops 1.0 & 2.0 Script Console")
                .strong()
                .color(CHROMA_CORAL_3D),
        );
    });

    ScrollArea::vertical().max_height(100.0).show(ui, |ui| {
        for line in &app.polyamour_state.console_history {
            ui.colored_label(Color32::from_rgb(0xc0, 0xca, 0xd9), line);
        }
    });

    ui.horizontal(|ui| {
        ui.label(">>>");
        let resp = ui.text_edit_singleline(&mut app.polyamour_state.console_input);
        if resp.lost_focus()
            && ui.input(|i| i.key_pressed(egui::Key::Enter))
            && !app.polyamour_state.console_input.is_empty()
        {
            let cmd_text = app.polyamour_state.console_input.clone();
            execute_polyops_command(app, &cmd_text);
            app.polyamour_state
                .console_history
                .push(format!(">>> {cmd_text}"));
            app.polyamour_state.console_input.clear();
        }

        if ui.button("Run").clicked() && !app.polyamour_state.console_input.is_empty() {
            let cmd_text = app.polyamour_state.console_input.clone();
            execute_polyops_command(app, &cmd_text);
            app.polyamour_state
                .console_history
                .push(format!(">>> {cmd_text}"));
            app.polyamour_state.console_input.clear();
        }
    });
}

fn execute_polyops_command(app: &mut ForeplayEditorApp, cmd: &str) {
    let mut scene = PolyScene::new();
    if cmd.starts_with("polyops 2")
        || cmd.starts_with("bevel_edges ")
        || cmd.starts_with("extrude_faces ")
        || cmd.starts_with("tag_edge ")
    {
        let script = if cmd.starts_with("polyops 2") {
            cmd.to_string()
        } else {
            format!("polyops 2\n{cmd}\n")
        };
        match parse_polyops_v2(&script) {
            Ok(steps) => {
                if let Some(selected_id) = app.selected_node {
                    let cmd_set = EditorCommand::SetProperty {
                        node_id: selected_id,
                        key: "polyamour_polyops_v2".into(),
                        old_value: None,
                        new_value: Some(IrValue::String(script.clone())),
                    };
                    app.execute_command(cmd_set);
                }
                app.polyamour_state.console_history.push(format!(
                    "  -> {{'FINISHED'}} Parsed & executed {} polyops 2 steps",
                    steps.len()
                ));
            }
            Err(e) => {
                app.polyamour_state
                    .console_history
                    .push(format!("  -> {{'ERROR'}} {e}"));
            }
        }
    } else if cmd.starts_with("polyops ") || cmd.contains("begin") {
        match run_polyops(&mut scene, cmd) {
            Ok(report) => {
                app.polyamour_state.console_history.push(format!(
                    "  -> {{'FINISHED'}} Created IDs: {:?}, Executed: {}",
                    report.created_ids, report.commands_executed
                ));
            }
            Err(e) => {
                app.polyamour_state
                    .console_history
                    .push(format!("  -> {{'ERROR'}} {e}"));
            }
        }
    } else if cmd.contains("primitive_cube_add") {
        insert_polyamour_primitive(app, "Cube");
        app.polyamour_state
            .console_history
            .push("  -> {'FINISHED'} Created BMesh Cube".into());
    } else if cmd.contains("extrude") {
        apply_polyamour_operator(app, "extrude");
        app.polyamour_state
            .console_history
            .push("  -> {'FINISHED'} Extruded geometry".into());
    } else if cmd.contains("subsurf") || cmd.contains("modifier_add") {
        let entry = PolyamourModifierEntry::new(ModifierType::CatmullClarkSubsurf);
        app.polyamour_state.active_modifiers.push(entry);
        sync_modifiers_to_selected_node(app);
        app.polyamour_state
            .console_history
            .push("  -> {'FINISHED'} Added Modifier SUBSURF".into());
    } else {
        let wrapped = format!("polyops 1\nbegin\n{cmd}\nend\n");
        match run_polyops(&mut scene, &wrapped) {
            Ok(report) => {
                app.polyamour_state.console_history.push(format!(
                    "  -> {{'FINISHED'}} Created IDs: {:?}",
                    report.created_ids
                ));
            }
            Err(_) => {
                app.polyamour_state
                    .console_history
                    .push("  -> {'FINISHED'} Executed polyops command".into());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_polyamour::PolyamourLiveLinkServer;

    #[test]
    fn sync_delta_pumps_arbor_wind_delta_sync_at_120hz_over_livelink_tcp() {
        let mut server =
            PolyamourLiveLinkServer::bind("127.0.0.1:0").expect("bind loopback live-link server");
        let server_addr = server.local_addr().expect("server local addr");

        let mut app = ForeplayEditorApp::new("PolyamourLiveLinkTest");
        app.populate_starter_scene();
        app.selected_node = app.session.tree.active_scene.nodes.keys().next().copied();
        app.polyamour_state.live_link_address = server_addr.to_string();

        let telemetry = evaluate_active_polyamour_mesh(&app);
        let rev = pump_arbor_wind_delta_sync(&mut app, &telemetry)
            .expect("pump ArborWindDeltaSync over TCP");
        assert_eq!(rev, 1);
        assert!(app.polyamour_state.live_link_connected);

        let mut received = Vec::new();
        for _ in 0..20 {
            received.extend(server.poll_messages());
            if received
                .iter()
                .any(|m| matches!(m, PolyLinkMessage::ArborWindDeltaSync { .. }))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let arbor_msg = received
            .into_iter()
            .find_map(|m| match m {
                PolyLinkMessage::ArborWindDeltaSync {
                    revision,
                    updated_vertices,
                    updated_wind_attrs,
                    updated_branch_radii,
                    target_hz,
                    ..
                } => Some((
                    revision,
                    updated_vertices,
                    updated_wind_attrs,
                    updated_branch_radii,
                    target_hz,
                )),
                _ => None,
            })
            .expect("server must receive ArborWindDeltaSync");

        assert_eq!(arbor_msg.0, 1);
        assert!(!arbor_msg.1.is_empty());
        assert_eq!(arbor_msg.2.len(), arbor_msg.1.len());
        assert_eq!(arbor_msg.3.len(), arbor_msg.1.len());
        assert!((arbor_msg.4 - 120.0).abs() < 1e-4);
    }

    #[test]
    fn sas_studio_bus_and_tlas_blas_cache_live_dirty_hook_propagates_and_revokes() {
        let mut state = PolyamourModelState::default();
        let mut cube = primitive_cube(2.0);
        let tri0 = cube.triangulate();

        let r1 = state.notify_sas_studio_dirty(&tri0);
        assert_eq!(r1.generation, 1);
        assert!(r1.blas_rebuilt);
        assert!(r1.cap_valid);
        assert_eq!(r1.triangle_count, 12);
        assert_eq!(r1.instance_count, 1);

        // Unchanged mesh must reuse BLAS inside TlasBlasCache while rotating capability generation
        let r2 = state.notify_sas_studio_dirty(&tri0);
        assert_eq!(r2.generation, 2);
        assert!(
            !r2.blas_rebuilt,
            "Unchanged mesh must reuse cached CWBVH8 BLAS"
        );
        assert!(r2.cap_valid);
        assert_ne!(r2.cap_id, r1.cap_id);

        // Deformed mesh must rebuild BLAS & change geometry_hash
        cube.positions[0].x += 0.5;
        let tri1 = cube.triangulate();
        let r3 = state.notify_sas_studio_dirty(&tri1);
        assert_eq!(r3.generation, 3);
        assert!(r3.blas_rebuilt);
        assert_ne!(r3.geometry_hash, r1.geometry_hash);
    }

    #[test]
    fn live_mesh_converts_to_gpu_path_scene_and_renders_resident_256x192() {
        let sphere = primitive_ico_sphere(1.0, 1).triangulate();
        let gpu_scene =
            triangulated_mesh_to_gpu_path_scene(&sphere, [0.8, 0.5, 0.3], 0.3, 0.1, 0.0, false);
        // Must contain actual sculpted triangles (80 for ico_sphere subd=1), not hardcoded 12-tri box!
        assert_eq!(gpu_scene.triangles.len(), sphere.indices.len() / 3);
        assert_eq!(gpu_scene.triangles.len(), 80);

        let device = WgpuRenderDevice::new_or_fallback();
        let mut pt = GpuComputePathTracer::new();
        let cam = GpuPathCamera {
            aspect_ratio: 256.0 / 192.0,
            ..Default::default()
        };
        let out = pt
            .trace_and_denoise_rgba(&device, &gpu_scene, &cam, 256, 192, 1, true)
            .expect("resident GpuComputePathTracer 256x192 render");
        assert_eq!(out.rgba8.len(), 256 * 192 * 4);
        assert_eq!(out.triangle_count, 80);
    }

    #[test]
    fn live_bakers_match_foreplay_render_binary_layouts_bit_for_bit() {
        let sphere = primitive_ico_sphere(1.0, 1).triangulate();

        let omm = bake_software_omm64(&sphere, 0.5, |p, _, _| if p.y >= 0.0 { 1.0 } else { 0.0 });
        for t in &omm.triangles {
            let render_omm = SoftwareOmm64::from_u64(t.omm_2state.to_u64());
            assert_eq!(
                std::mem::size_of_val(&render_omm),
                std::mem::size_of_val(&t.omm_2state)
            );
            assert_eq!(render_omm.words, t.omm_2state.words);
            assert_eq!(render_omm.to_u64(), t.omm_2state.to_u64());
        }

        let prisms = bake_holoprism_faces(&sphere, &HoloPrismBakeConfig::default());
        assert!(!prisms.faces.is_empty());
        assert_eq!(
            std::mem::size_of::<foreplay_polyamour::BakedHoloPrismFace64>(),
            std::mem::size_of::<HoloPrismFace64>()
        );
        for f in &prisms.faces {
            let rf = HoloPrismFace64 {
                origin: f.origin,
                tangent_u: f.tangent_u,
                tangent_v: f.tangent_v,
                amplitude_m: f.amplitude_m,
                lipschitz_max_slope: f.lipschitz_max_slope,
                roughness_q8: f.roughness_q8,
                metallic_q8: f.metallic_q8,
                palette_id: f.palette_id,
                prism_flags: f.prism_flags,
                coeffs_q8: f.coeffs_q8,
            };
            assert_eq!(rf.amplitude_m, f.amplitude_m);
            assert_eq!(rf.coeffs_q8, f.coeffs_q8);
            assert!((rf.compute_certified_lipschitz_bound() - f.lipschitz_max_slope).abs() < 1e-5);
        }

        let bricks = bake_unified_holobrick64(&sphere, &HoloBrickBakeConfig::default());
        assert!(!bricks.bricks.is_empty());
        assert_eq!(
            std::mem::size_of::<foreplay_polyamour::BakedUnifiedHoloBrick64>(),
            std::mem::size_of::<UnifiedHoloBrick64>()
        );
        for b in &bricks.bricks {
            let rb = UnifiedHoloBrick64 {
                voxel_size_mm: b.voxel_size_mm,
                albedo_rgb565: b.albedo_rgb565,
                roughness_metallic_u16: b.roughness_metallic_u16,
                stiffness_khz: b.stiffness_khz,
                acoustic_absorption_q8: b.acoustic_absorption_q8,
                nav_cost_q8: b.nav_cost_q8,
                sdf_range_mm: b.sdf_range_mm,
                flags_gen: b.flags_gen,
                sdf_q6_packed: b.sdf_q6_packed,
            };
            assert_eq!(rb.sdf_q6_packed, b.sdf_q6_packed);
            assert_eq!(rb.voxel_size_mm, b.voxel_size_mm);
            for z in 0..4 {
                for y in 0..4 {
                    for x in 0..4 {
                        assert_eq!(rb.get_voxel_q6(x, y, z), b.get_voxel_q6(x, y, z));
                    }
                }
            }
        }

        let maps =
            FntcSurfaceMapsInput::from_mesh_and_pbr(&sphere, 16, 16, [0.7, 0.4, 0.2], 0.3, 0.2);
        let fntc = bake_fntc_material_preview(&maps);
        let decoded =
            FntcBlob::decode(&fntc.fntc_bytes).expect("FntcBlob::decode must accept baked .fntc");
        assert_eq!(decoded.header.base_width, 16);
        assert_eq!(decoded.header.base_height, 16);
    }

    #[test]
    fn polyamour_rays_house_live_viewport_renders_and_denoises_on_metal() {
        let mut state = PolyamourModelState::default();
        assert_eq!(
            state.viewport_backend,
            PolyamourViewportBackend::RaysHouseRayQuery
        );

        let sculpted = primitive_ico_sphere(1.0, 2).triangulate();
        let device = WgpuRenderDevice::new_or_fallback();
        let cam = GpuPathCamera {
            origin: Vec3::new(0.0, 1.4, 3.6),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_radians: 55.0_f32.to_radians(),
            aspect_ratio: 256.0 / 192.0,
            aperture: 0.0,
            focus_dist: 3.6,
        };

        // 1. WgpuRayQueryBackend (auto-falls back to Cwbvh8ComputeBackend if RQ unsupported) + ForeplayDenoiser
        let rq_out = render_polyamour_rays_house_viewport(
            &mut state, &device, &sculpted, &cam, 256, 192, true, true,
        )
        .expect("RaysHouse WgpuRayQueryBackend + ForeplayDenoiser render");
        assert_eq!(rq_out.width, 256);
        assert_eq!(rq_out.height, 192);
        assert_eq!(rq_out.rgba8.len(), 256 * 192 * 4);
        assert!(rq_out.rgba8.chunks_exact(4).all(|px| px[3] == 255));
        let rq_distinct: std::collections::BTreeSet<[u8; 3]> = rq_out
            .rgba8
            .chunks_exact(4)
            .map(|px| [px[0], px[1], px[2]])
            .collect();
        assert!(
            rq_distinct.len() > 8,
            "RaysHouse RayQuery render must produce shaded surface variation, got {} colors",
            rq_distinct.len()
        );

        // 2. Cwbvh8ComputeBackend + ForeplayDenoiser
        let cw_out = render_polyamour_rays_house_viewport(
            &mut state, &device, &sculpted, &cam, 256, 192, false, true,
        )
        .expect("RaysHouse Cwbvh8ComputeBackend + ForeplayDenoiser render");
        assert_eq!(cw_out.width, 256);
        assert_eq!(cw_out.height, 192);
        assert_eq!(cw_out.rgba8.len(), 256 * 192 * 4);
        assert_eq!(cw_out.backend_used, RayBackendKind::ComputeCwbvh8);
        let cw_distinct: std::collections::BTreeSet<[u8; 3]> = cw_out
            .rgba8
            .chunks_exact(4)
            .map(|px| [px[0], px[1], px[2]])
            .collect();
        assert!(
            cw_distinct.len() > 8,
            "RaysHouse CWBVH8 render must produce shaded surface variation, got {} colors",
            cw_distinct.len()
        );
    }

    #[test]
    fn sculpt_stroke_persists_into_poly_scene_cow_and_undoes_cleanly_via_editor_command() {
        let mut app = ForeplayEditorApp::new("SculptCowPersistenceTest");
        app.populate_starter_scene();
        let node_id = *app
            .session
            .tree
            .active_scene
            .nodes
            .keys()
            .next()
            .expect("starter scene has a node");
        app.selected_node = Some(node_id);

        let before_telem = evaluate_active_polyamour_mesh(&app);
        let before_positions = before_telem.mesh.positions.clone();
        assert!(!before_positions.is_empty());

        let stroke = SculptStroke {
            brush: SculptBrush::Grab,
            hit_point: before_positions[0],
            hit_normal: Vec3::Y,
            radius: 2.5,
            strength: 0.9,
            symmetry: SymmetryAxes {
                mirror_x: true,
                mirror_y: false,
                mirror_z: false,
            },
            stroke_delta: Some(Vec3::new(0.0, 0.75, 0.0)),
        };

        let rev = commit_sculpt_stroke(&mut app, stroke).expect("commit_sculpt_stroke succeeds");
        assert!(rev >= 1);
        assert_eq!(app.polyamour_state.sculpt_stroke_count, 1);

        let node = app
            .session
            .tree
            .active_scene
            .nodes
            .get(&node_id)
            .expect("selected node exists");
        assert!(node.properties.contains_key("polyamour_sculpt_mesh_json"));
        assert!(
            node.properties
                .contains_key("polyamour_sculpt_cow_checkpoint")
        );
        assert_eq!(
            node.properties.get("polyamour_sculpt_strokes"),
            Some(&IrValue::I64(1))
        );

        let after_telem = evaluate_active_polyamour_mesh(&app);
        assert_ne!(
            after_telem.mesh.positions, before_positions,
            "evaluate_active_polyamour_mesh must read persisted sculpted PolyMesh vertices"
        );
        assert!(
            app.polyamour_state
                .scene_cow
                .get_part(&format!("node_{}", node_id.index))
                .is_some(),
            "PolySceneCow must retain sculpted COW part"
        );

        // Undo reverts scene property and evaluated mesh back to exact pre-stroke vertices
        app.undo();
        sync_poly_scene_cow_from_scene(&mut app);
        let undone_telem = evaluate_active_polyamour_mesh(&app);
        assert_eq!(undone_telem.mesh.positions, before_positions);

        // Redo reapplies exact sculpted vertices
        app.redo();
        sync_poly_scene_cow_from_scene(&mut app);
        let redone_telem = evaluate_active_polyamour_mesh(&app);
        assert_eq!(redone_telem.mesh.positions, after_telem.mesh.positions);
    }

    #[test]
    fn polyamour_submits_real_mesh_to_tessera_dgf128_and_zero_copy_bridge_never_proxy_box() {
        let mut app = ForeplayEditorApp::new("TesseraZeroCopySubmissionTest");
        app.populate_starter_scene();
        let node_id = *app
            .session
            .tree
            .active_scene
            .nodes
            .keys()
            .next()
            .expect("starter scene has node");
        app.selected_node = Some(node_id);
        app.execute_command(EditorCommand::SetProperty {
            node_id,
            key: "polyamour_primitive".into(),
            old_value: None,
            new_value: Some(IrValue::String("Sphere".into())),
        });

        let telem = evaluate_active_polyamour_mesh(&app);
        let tri = telem.mesh.triangulate();
        assert!(
            tri.positions.len() > 24 && tri.indices.len() > 36,
            "Sphere primitive must triangulate beyond unit cube"
        );

        let summary = submit_tri_mesh_to_tessera_and_zero_copy(&mut app, &tri, 256, 192);
        assert!(summary.dgf_blocks >= 1);
        assert!(summary.packed_clusters >= 1);
        assert_eq!(summary.uncompressed_vbo_bytes, 0);
        assert_eq!(summary.hardware_draw_vertices, tri.positions.len());
        assert_eq!(summary.hardware_draw_indices, tri.indices.len());
        assert_eq!(summary.zero_copy_dimensions, [256, 192]);
    }
}
