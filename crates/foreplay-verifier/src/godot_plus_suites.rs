// SPDX-License-Identifier: GPL-3.0-only
//! Wave 2 Godot-Plus Cross-Crate Integration & Adversarial Fuzzing Suites
//! (`crates/foreplay-verifier/src/godot_plus_suites.rs`).
//!
//! Combines all landed Wave 1 modules across `foreplay-ir`, `foreplay-core`,
//! `foreplay-render`, `foreplay-physics`, `foreplay-audio`, `foreplay-net`,
//! `foreplay-assets`, `foreplay-platform`, and `foreplay-export`:
//!
//! 1. **End-to-End Integration Pipelines:**
//!    - `verify_godot_plus_csg_nav_crowd_rapier_pipeline`
//!    - `verify_godot_plus_noise_curve_lightmap_gdshader_hdr_pipeline`
//!    - `verify_godot_plus_resource_dag_mod_vfs_pck_config_pipeline`
//!    - `verify_godot_plus_multiplayer_audio_xr_pipeline`
//! 2. **Adversarial `proptest`-Compatible Invariant Checkers & Receipt Suite:**
//!    - `check_degenerate_triangles_resilience`
//!    - `check_nan_inf_velocities_resilience`
//!    - `check_overlapping_fog_and_decals_stress`
//!    - `check_random_gdshader_fuzz`
//!    - `check_pck_bitflip_tamper_fuzz`
//!    - `check_cyclic_dependency_graph_rejection`
//!    - `check_tween_and_curve3d_monotonicity`
//!
//! Zero `unsafe` code.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, RwLock};

use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_assets::mod_vfs::{ModLayer, ModOverlayVfs};
use foreplay_assets::resource_loader::{
    DependencyDag, FscnFormatLoader, JsonManifestFormatLoader, LoadPriority,
    ModOverlayResourceSource, ResidencyBudget, ResourceFormatLoader, ResourceLoadError,
    ResourceLoader, ResourceLoaderConfig, ResourceSource, ThreadLoadStatus,
};
use foreplay_audio::{
    AcousticReverbZone, AcousticReverbZoneBlender, AudioBusKind, AudioEffectCapture,
    AudioListener3D, AudioServer, AudioStreamInteractive, AudioStreamPlayer3D,
    AudioStreamSynchronized, ClipSelector, FadeCurveShape, FadeMode, InteractiveClip,
    SpatialSceneSource, TransitionFromTime, TransitionRule, TransitionToTime,
};
use foreplay_core::csg::{CsgMesh, CsgOperation, CsgPrimitive, CsgTreeNode, csg_boolean};
use foreplay_core::nav_baker::{NavBakeConfig, NavGeometryInput, bake_navmesh, bake_tiled_navmesh};
use foreplay_core::nav_crowd::{
    CrowdAgent, NavCrowdManager, NavMapQuery, NavigationLayers, NavigationObstacle3D,
};
use foreplay_core::tween_theme::{
    EaseType, TransitionType, Tween, TweenValue, evaluate_transition_ease,
};
use foreplay_export::pck_archive::{
    ConfigVariant, GodotConfigFile, PackOverlayVfs, PckArchive, PckFormatVersion, PckPackOptions,
    PckPacker, sha256_digest,
};
use foreplay_ir::curves_noise::{
    Curve3D, FastNoiseLite, NoiseTextureGenerator, NoiseType, PathFollow3D,
};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_net::godot_multiplayer::{
    MultiplayerError, PropertyQuantization, ReplicatedPropertyConfig, ReplicationMode, RpcConfig,
    RpcMode, RpcTransferMode, SERVER_PEER_ID, SceneMultiplayer, SceneReplicationConfig,
    TARGET_PEER_BROADCAST,
};
use foreplay_physics::{
    BodyType, CharacterBody3D, Collider3D, PhysicalBoneSimulator3D, RagdollJointBackend,
    RapierSpace3D, RigidBodyConfig3D, ShapeConfig3D, SoftBody3D,
};
use foreplay_platform::input_map::InputServer;
use foreplay_platform::xr_server::{
    DepthRange, FoveationLevel, FoveationProfile, SimulatedOpenXrInterface, TrackingOrigin,
    XRHandTracker, XRPose, XRServer, XrActionSet, XrActionSpec, XrActionType, XrActionValue,
    XrFinger, XrHandSide, XrInteractionProfile, XrTransform,
};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::clustered_decals::{
    ClusteredDecalSurface, ClusteredDecalsInput, DecalClusterConfig, PbrDecalDesc,
    evaluate_clustered_decals_cpu,
};
use foreplay_render::clustered_lighting::{
    ClusteredLight3D, ShadowConfig, ShadowStabilizationMode,
};
use foreplay_render::gi_probes::{
    GiEnvironment, LightmapShVolume, PmremCubemap, ReflectionProbe, SkyEnvironmentDesc,
};
use foreplay_render::lightmapper_bake::{
    LightmapBakeConfig, LightmapBakeInput, LightmapLight, LightmapTriangle, TetrahedralProbeVolume,
    bake_lightmap_cpu, bake_lightmap_gpu, build_lightmap_bvh,
};
use foreplay_render::shader::{ShaderType, compile_gdshader};
use foreplay_render::volumetric_fog::{
    FogLightDesc, FogVolumeDesc, FroxelGridConfig, VolumetricFogInput, evaluate_volumetric_fog_cpu,
};
use foreplay_render::wgpu_backend::{HardwareDrawItem3D, HardwareSceneConfig, WgpuRenderDevice};

use crate::VerificationReceipt;

// ============================================================================
// Pipeline 1: CSG -> Tiled NavMesh -> RVO2 Crowd -> Rapier Character / Ragdoll / SoftBody
// ============================================================================

fn build_csg_stairs_arena() -> CsgMesh {
    // Root group at IDENTITY so child world transforms do not compound with the floor offset
    let mut root = CsgTreeNode {
        operation: CsgOperation::Union,
        transform: Mat4::IDENTITY,
        primitive: None,
        material_id: 0,
        children: Vec::new(),
    };

    // 14m x 12m lower floor slab with top surface at y = 0.0
    root.add_child(
        CsgTreeNode::from_primitive(
            CsgPrimitive::Box {
                size: Vec3::new(14.0, 1.0, 12.0),
            },
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)),
        )
        .with_operation(CsgOperation::Union)
        .with_material(0),
    );

    // Upper terrace with top surface at y = 1.2m
    root.add_child(
        CsgTreeNode::from_primitive(
            CsgPrimitive::Box {
                size: Vec3::new(5.0, 1.2, 8.0),
            },
            Mat4::from_translation(Vec3::new(4.5, 0.6, 0.0)),
        )
        .with_operation(CsgOperation::Union)
        .with_material(1),
    );

    // 5 staircase risers climbing 0.24m per step (<= 0.28m capsule clearance) from x = -1.6 to x = 2.0
    for step in 0..5 {
        let h = 0.24 * (step as f32 + 1.0);
        let cx = -1.2 + (step as f32) * 0.7;
        root.add_child(
            CsgTreeNode::from_primitive(
                CsgPrimitive::Box {
                    size: Vec3::new(0.85, h, 4.0),
                },
                Mat4::from_translation(Vec3::new(cx, h * 0.5, 0.0)),
            )
            .with_operation(CsgOperation::Union)
            .with_material(2),
        );
    }

    // Subtract a recessed alcove notch at the far edge of the upper terrace
    root.add_child(
        CsgTreeNode::from_primitive(
            CsgPrimitive::Box {
                size: Vec3::new(1.5, 0.8, 2.0),
            },
            Mat4::from_translation(Vec3::new(6.8, 1.2, 0.0)),
        )
        .with_operation(CsgOperation::Subtraction)
        .with_material(3),
    );

    root.evaluate()
}

/// Verifies end-to-end integration across `foreplay-core::csg`, `foreplay-core::nav_baker`,
/// `foreplay-core::nav_crowd`, and `foreplay-physics::{RapierSpace3D, CharacterBody3D,
/// PhysicalBoneSimulator3D, SoftBody3D}`.
pub fn verify_godot_plus_csg_nav_crowd_rapier_pipeline() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. CSG boolean level generation & watertight check
    cases_executed += 1;
    let level_mesh = build_csg_stairs_arena();
    if !level_mesh.is_watertight()
        || level_mesh.triangle_count() < 12
        || level_mesh.signed_volume() <= 10.0
    {
        eprintln!(
            "[P1.1] level_mesh watertight={} tris={} vol={}",
            level_mesh.is_watertight(),
            level_mesh.triangle_count(),
            level_mesh.signed_volume()
        );
        invariants_held = false;
    }

    // Check pairwise csg_boolean directly too
    cases_executed += 1;
    let carved_pillar = csg_boolean(
        &CsgPrimitive::Box {
            size: Vec3::splat(2.0),
        },
        Mat4::IDENTITY,
        &CsgPrimitive::Box {
            size: Vec3::new(1.0, 2.4, 1.0),
        },
        Mat4::from_translation(Vec3::new(0.6, 0.0, 0.0)),
        CsgOperation::Subtraction,
    );
    if !carved_pillar.is_watertight() || carved_pillar.signed_volume() <= 0.0 {
        eprintln!(
            "[P1.1b] carved_pillar watertight={} vol={}",
            carved_pillar.is_watertight(),
            carved_pillar.signed_volume()
        );
        invariants_held = false;
    }

    // 2. NavGeometryInput -> tiled + single NavMesh baking over stairs
    cases_executed += 1;
    let nav_geo = level_mesh.to_nav_geometry();
    let tiled_cfg = NavBakeConfig {
        cell_size: 0.25,
        cell_height: 0.1,
        agent_radius: 0.35,
        agent_height: 1.8,
        agent_max_climb: 0.45,
        agent_max_slope_deg: 48.0,
        region_min_area: 4,
        region_merge_area: 12,
        tile_size: 16,
        border_size: 3,
        ..Default::default()
    };
    let tiled_res = bake_tiled_navmesh(&nav_geo, &tiled_cfg);
    match tiled_res {
        Ok(tiled) => {
            if tiled.tiles.len() < 2 {
                eprintln!("[P1.2a] tiled.tiles.len()={}", tiled.tiles.len());
                invariants_held = false;
            }
            let tiled_nav = tiled.to_nav_mesh();
            if tiled_nav.polygons.is_empty() {
                eprintln!("[P1.2b] tiled_nav empty");
                invariants_held = false;
            }
            let has_lower = tiled_nav
                .polygons
                .iter()
                .enumerate()
                .any(|(i, _)| tiled_nav.polygon_centroid(i).is_some_and(|c| c[1] < 0.3));
            let has_upper = tiled_nav
                .polygons
                .iter()
                .enumerate()
                .any(|(i, _)| tiled_nav.polygon_centroid(i).is_some_and(|c| c[1] > 0.9));
            if !has_lower || !has_upper {
                let ys: Vec<f32> = tiled_nav
                    .polygons
                    .iter()
                    .enumerate()
                    .filter_map(|(i, _)| tiled_nav.polygon_centroid(i).map(|c| c[1]))
                    .collect();
                let tile_counts: Vec<((i32, i32), usize)> = tiled
                    .tiles
                    .iter()
                    .map(|(&k, t)| (k, t.poly_mesh.polygons.len()))
                    .collect();
                eprintln!(
                    "[P1.2c] has_lower={has_lower} has_upper={has_upper} polys={} ys={ys:?} tiles={tile_counts:?}",
                    tiled_nav.polygons.len()
                );
                invariants_held = false;
            }
        }
        Err(e) => {
            eprintln!("[P1.2err] bake_tiled_navmesh err={e:?}");
            invariants_held = false;
        }
    }

    cases_executed += 1;
    let single_cfg = NavBakeConfig {
        tile_size: 0,
        ..tiled_cfg
    };
    let solved_path_pts = match bake_navmesh(&nav_geo, &single_cfg) {
        Ok(baked) => {
            let map_query = NavMapQuery::new(&baked.nav_mesh);
            if let Some(path) = map_query.find_path(
                Vec3::new(-4.5, 0.0, 0.0),
                Vec3::new(4.5, 1.2, 0.0),
                NavigationLayers::LAYER_1,
            ) {
                let pts = path.positions();
                if pts.len() < 2
                    || pts.first().is_none_or(|p| p.x > -2.0)
                    || pts.last().is_none_or(|p| p.y < 0.85)
                {
                    eprintln!("[P1.2d] path pts={pts:?}");
                    invariants_held = false;
                }
                pts
            } else {
                eprintln!(
                    "[P1.2e] find_path returned None (polys={})",
                    baked.nav_mesh.polygons.len()
                );
                invariants_held = false;
                Vec::new()
            }
        }
        Err(e) => {
            eprintln!("[P1.2f] bake_navmesh err={e:?}");
            invariants_held = false;
            Vec::new()
        }
    };

    // 3. RVO2 NavCrowdManager steering along corridor + crossing agents + obstacle
    cases_executed += 1;
    let mut crowd = NavCrowdManager::new();
    crowd.add_obstacle(NavigationObstacle3D::cylinder(
        1,
        Vec3::new(-2.5, 0.0, 0.0),
        0.6,
        2.0,
    ));
    let targets = [
        solved_path_pts
            .last()
            .copied()
            .unwrap_or(Vec3::new(4.0, 0.0, 0.0)),
        Vec3::new(-5.0, 0.0, 0.5),
        Vec3::new(-3.0, 0.0, -3.5),
        Vec3::new(-3.0, 0.0, 3.5),
    ];
    let starts = [
        Vec3::new(-5.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::new(-3.0, 0.0, 3.5),
        Vec3::new(-3.0, 0.0, -3.5),
    ];
    for (idx, (&start, &goal)) in starts.iter().zip(targets.iter()).enumerate() {
        let mut ag = CrowdAgent::new((idx + 1) as u64, start, 0.35, 2.5);
        ag.preferred_velocity = (goal - start).normalize_or_zero() * 2.0;
        crowd.add_agent(ag);
    }

    let mut min_pair_ratio = f32::INFINITY;
    for _ in 0..80 {
        for (i, &goal) in targets.iter().enumerate() {
            let pos = crowd.agents[i].position;
            let to_goal = Vec3::new(goal.x - pos.x, 0.0, goal.z - pos.z);
            let dist = to_goal.length();
            crowd.agents[i].preferred_velocity = if dist > 0.1 {
                (to_goal / dist) * crowd.agents[i].max_speed.min(dist * 2.0)
            } else {
                Vec3::ZERO
            };
        }
        crowd.step(1.0 / 30.0);
        for i in 0..crowd.agents.len() {
            let a = &crowd.agents[i];
            if !a.position.is_finite() || !a.velocity.is_finite() {
                invariants_held = false;
            }
            for j in (i + 1)..crowd.agents.len() {
                let b = &crowd.agents[j];
                let dx = a.position.x - b.position.x;
                let dz = a.position.z - b.position.z;
                let dist = (dx * dx + dz * dz).sqrt();
                min_pair_ratio = min_pair_ratio.min(dist / (a.radius + b.radius));
            }
        }
    }
    if min_pair_ratio < 0.85 {
        eprintln!("[P1.3] min_pair_ratio={min_pair_ratio}");
        invariants_held = false;
    }

    // 4. RapierSpace3D + TriMesh CSG level + stairs + slope + moving platform + PhysicalBoneSimulator3D + SoftBody3D
    cases_executed += 1;
    let mut space = RapierSpace3D::new();

    // Register watertight CSG arena as a fixed TriMesh collider
    let csg_id = NodeId::new(100, 1).expect("valid NodeId");
    space.add_rigid_body(
        csg_id,
        &RigidBodyConfig3D {
            body_type: BodyType::Fixed,
            position: Vec3::ZERO,
            ..Default::default()
        },
    );
    let csg_verts: Vec<Vec3> = level_mesh
        .positions
        .iter()
        .copied()
        .map(Vec3::from)
        .collect();
    let csg_tris: Vec<[u32; 3]> = level_mesh
        .indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    space.add_collider(
        csg_id,
        ShapeConfig3D::TriMesh {
            vertices: csg_verts,
            indices: csg_tris,
        },
        0.0,
        0.6,
        1,
        1,
    );

    // Add 22-degree slope ramp at z = -8.0
    let slope_id = NodeId::new(101, 1).expect("valid NodeId");
    space.add_rigid_body(
        slope_id,
        &RigidBodyConfig3D {
            body_type: BodyType::Fixed,
            position: Vec3::new(0.0, 0.7, -8.5),
            rotation: Quat::from_rotation_z(22.0_f32.to_radians()),
            ..Default::default()
        },
    );
    space.add_collider(
        slope_id,
        ShapeConfig3D::Cuboid {
            half_extents: Vec3::new(4.0, 0.15, 1.5),
        },
        0.0,
        0.6,
        1,
        1,
    );

    // Add kinematic moving platform at z = 9.0 moving +X at 2.5 m/s
    let plat_id = NodeId::new(102, 1).expect("valid NodeId");
    space.add_rigid_body(
        plat_id,
        &RigidBodyConfig3D {
            body_type: BodyType::KinematicVelocityBased,
            position: Vec3::new(0.0, 0.5, 9.0),
            linear_velocity: Vec3::new(2.5, 0.0, 0.0),
            ..Default::default()
        },
    );
    space.add_collider(
        plat_id,
        ShapeConfig3D::Cuboid {
            half_extents: Vec3::new(2.5, 0.2, 2.0),
        },
        0.0,
        0.6,
        1,
        1,
    );

    // Character A: SeparationRay + Capsule climbing CSG staircase
    let stair_shape = ShapeConfig3D::Compound(vec![
        (
            Vec3::new(0.0, 0.98, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::CapsuleY {
                half_height: 0.4,
                radius: 0.3,
            },
        ),
        (
            Vec3::new(0.0, 0.6, 0.0),
            Quat::IDENTITY,
            ShapeConfig3D::SeparationRay {
                length: 0.65,
                slide_on_slope: false,
            },
        ),
    ]);
    let mut stair_walker = CharacterBody3D::new(
        NodeId::new(110, 1).expect("valid NodeId"),
        Vec3::new(-2.0, 0.05, 0.0),
        Collider3D::Sphere { radius: 0.3 },
    )
    .with_shape(stair_shape);

    // Character B: Slope climber on 22-deg ramp
    let mut slope_walker = CharacterBody3D::new(
        NodeId::new(111, 1).expect("valid NodeId"),
        Vec3::new(-2.0, 0.9, -8.5),
        Collider3D::Sphere { radius: 0.35 },
    );

    // Character C: Rider carried by kinematic moving platform
    let mut plat_rider = CharacterBody3D::new(
        NodeId::new(112, 1).expect("valid NodeId"),
        Vec3::new(0.0, 1.15, 9.0),
        Collider3D::Sphere { radius: 0.35 },
    );

    // Ragdoll PhysicalBoneSimulator3D landing on CSG lower floor
    let mut ragdoll = PhysicalBoneSimulator3D::new_humanoid_preset(
        200,
        Vec3::new(-4.5, 1.5, -3.5),
        RagdollJointBackend::ImpulseJoints,
    );
    ragdoll.set_all_motor_strength(50.0, 10.0, 45.0);
    ragdoll.start_simulation(&mut space);

    // SoftBody3D cloth grid pinned to a moving rigid rod
    let rod_id = NodeId::new(103, 1).expect("valid NodeId");
    space.add_rigid_body(
        rod_id,
        &RigidBodyConfig3D {
            body_type: BodyType::KinematicVelocityBased,
            position: Vec3::new(-4.0, 2.2, 3.0),
            linear_velocity: Vec3::new(0.4, 0.0, 0.0),
            ..Default::default()
        },
    );
    let mut cloth = SoftBody3D::new_cloth_grid(
        NodeId::new(120, 1).expect("valid NodeId"),
        Vec3::new(-4.4, 2.2, 3.0),
        Vec3::new(0.8, 0.0, 0.0),
        Vec3::new(0.0, -0.8, 0.0),
        4,
        4,
        1.2,
        1e-4,
        1e-3,
    );
    for c in 0..4 {
        let local_x = -0.4 + (c as f32 / 3.0) * 0.8;
        cloth.attach_vertex_to_body(c, rod_id, Vec3::new(local_x, 0.0, 0.0));
    }

    let dt = 1.0 / 60.0;
    for _ in 0..95 {
        stair_walker.velocity = Vec3::new(3.5, -2.0, 0.0);
        stair_walker.move_and_slide_rapier(dt, &mut space);

        slope_walker.velocity = Vec3::new(2.2, -3.0, 0.0);
        slope_walker.move_and_slide_rapier(dt, &mut space);

        plat_rider.velocity = Vec3::new(0.0, -3.0, 0.0);
        plat_rider.move_and_slide_rapier(dt, &mut space);

        ragdoll.apply_pd_motors(dt, &mut space);
        space.step(dt);
        cloth.step(dt, &mut space);
    }

    // Verify SeparationRay climbed CSG stairs onto terrace (y >= 1.15)
    if !stair_walker.is_on_floor() || stair_walker.position.x < 1.8 || stair_walker.position.y < 1.1
    {
        eprintln!(
            "[P1.4a] stair_walker on_floor={} pos={:?}",
            stair_walker.is_on_floor(),
            stair_walker.position
        );
        invariants_held = false;
    }
    // Verify slope climber stayed grounded and gained elevation along 22-deg ramp
    if !slope_walker.is_on_floor() || slope_walker.position.y < 0.75 {
        eprintln!(
            "[P1.4b] slope_walker on_floor={} pos={:?}",
            slope_walker.is_on_floor(),
            slope_walker.position
        );
        invariants_held = false;
    }
    // Verify moving platform velocity carryover
    if !plat_rider.is_on_floor()
        || plat_rider.get_platform_velocity().x < 2.0
        || plat_rider.position.x < 3.0
    {
        eprintln!(
            "[P1.4c] plat_rider on_floor={} pvel={:?} pos={:?}",
            plat_rider.is_on_floor(),
            plat_rider.get_platform_velocity(),
            plat_rider.position
        );
        invariants_held = false;
    }
    // Verify ragdoll joint limits & finite poses
    let poses = ragdoll.read_bone_poses(&space);
    let telemetry = ragdoll.verify_joint_limits(&space);
    if poses.len() != 7
        || poses
            .iter()
            .any(|p| !p.position.is_finite() || !p.rotation.is_finite() || p.position.y < -0.2)
        || telemetry
            .iter()
            .any(|t| !t.anchor_separation.is_finite() || t.anchor_separation > 0.12)
    {
        eprintln!(
            "[P1.4d] ragdoll poses={} telemetry={telemetry:?}",
            poses.len()
        );
        invariants_held = false;
    }
    // Verify SoftBody3D particles followed moving rod and remained finite
    let rod_pos = space.get_body_position(rod_id).unwrap_or(Vec3::ZERO);
    if cloth.particles.iter().any(|p| !p.position.is_finite())
        || (cloth.particles[0].position.x - (rod_pos.x - 0.4)).abs() > 0.05
    {
        eprintln!(
            "[P1.4e] cloth p0={:?} rod={rod_pos:?}",
            cloth.particles[0].position
        );
        invariants_held = false;
    }

    VerificationReceipt {
        suite_name: "godot_plus_csg_nav_crowd_rapier_pipeline".to_owned(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Pipeline 2: FastNoiseLite/Curve3D -> Lightmap/Probe -> GDShader (5 Domains) -> HDR/CSM
// ============================================================================

/// Validates WGSL via `wgpu::naga` AND, when a live `wgpu::Device` is present, via
/// `create_shader_module` inside `ErrorFilter::Validation`.
fn validate_wgsl_with_device(
    label: &str,
    wgsl: &str,
    device: Option<&wgpu::Device>,
) -> Result<(), String> {
    use wgpu::naga::{
        front::wgsl as naga_wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };

    let module = naga_wgsl::parse_str(wgsl)
        .map_err(|e| format!("[{label}] Naga parse failed: {}", e.emit_to_string(wgsl)))?;
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .map_err(|e| {
            format!(
                "[{label}] Naga validation failed: {}",
                e.emit_to_string(wgsl)
            )
        })?;

    if let Some(dev) = device {
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let _module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("[{label}] wgpu validation error: {err}"));
        }
    }
    Ok(())
}

/// Verifies end-to-end integration across `foreplay-ir::curves_noise`,
/// `foreplay-render::lightmapper_bake`, `foreplay-render::shader` (all 5 domains + `wgpu`),
/// `foreplay-render::gi_probes`, and `foreplay-render::wgpu_backend::WgpuRenderDevice`.
pub fn verify_godot_plus_noise_curve_lightmap_gdshader_hdr_pipeline() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. FastNoiseLite terrain heightmap + Curve3D / PathFollow3D
    cases_executed += 1;
    let mut noise = FastNoiseLite::new(42);
    noise.noise_type = NoiseType::OpenSimplex2;
    noise.frequency = 0.08;
    noise.fractal_octaves = 4;

    let tex_gen = NoiseTextureGenerator {
        noise: noise.clone(),
        ..Default::default()
    };
    let heightmap = tex_gen.generate_heightmap_f32(8, 8);
    let normal_rgba = tex_gen.generate_normal_map_rgba8(8, 8);
    if heightmap.len() != 64
        || normal_rgba.len() != 64 * 4
        || heightmap.iter().any(|h| !h.is_finite())
    {
        invariants_held = false;
    }

    let mut curve = Curve3D::new();
    curve.add_point([-3.0, 1.2, 0.0], [0.0, 0.0, 0.0], [1.0, 0.4, 0.5], 0.0);
    curve.add_point([0.0, 1.8, 1.2], [-1.0, 0.0, 0.0], [1.0, 0.0, -0.5], 0.1);
    curve.add_point([3.0, 1.3, 0.0], [-1.0, -0.2, 0.0], [0.0, 0.0, 0.0], 0.0);
    let baked_len = curve.get_baked_length();
    if !baked_len.is_finite() || baked_len < 5.0 {
        invariants_held = false;
    }
    let mut follower = PathFollow3D::default();
    follower.set_progress_ratio(0.5, &mut curve);
    let path_sample = follower.evaluate(&mut curve);
    if !path_sample.position.iter().all(|c| c.is_finite()) {
        invariants_held = false;
    }

    // 2. Build noise-displaced ground mesh triangles -> bake_lightmap_gpu + TetrahedralProbeVolume
    cases_executed += 1;
    let mut lm_tris = Vec::new();
    let grid_n = 4usize;
    let span = 8.0_f32;
    for gz in 0..grid_n {
        for gx in 0..grid_n {
            let u0 = gx as f32 / grid_n as f32;
            let u1 = (gx + 1) as f32 / grid_n as f32;
            let v0 = gz as f32 / grid_n as f32;
            let v1 = (gz + 1) as f32 / grid_n as f32;
            let pt = |u: f32, v: f32| {
                let x = (u - 0.5) * span;
                let z = (v - 0.5) * span;
                let y = noise.get_noise_2d(x * 10.0, z * 10.0) * 0.25;
                Vec3::new(x, y, z)
            };
            let p00 = pt(u0, v0);
            let p10 = pt(u1, v0);
            let p11 = pt(u1, v1);
            let p01 = pt(u0, v1);
            lm_tris.push(LightmapTriangle::new(
                [p00, p10, p11],
                [Vec3::Y; 3],
                [Vec2::new(u0, v0), Vec2::new(u1, v0), Vec2::new(u1, v1)],
                0,
                [0.7, 0.72, 0.75],
                [0.0; 3],
                true,
            ));
            lm_tris.push(LightmapTriangle::new(
                [p00, p11, p01],
                [Vec3::Y; 3],
                [Vec2::new(u0, v0), Vec2::new(u1, v1), Vec2::new(u0, v1)],
                0,
                [0.7, 0.72, 0.75],
                [0.0; 3],
                true,
            ));
        }
    }

    let probe_vol = TetrahedralProbeVolume::new(
        Vec3::new(-4.0, -0.5, -4.0),
        Vec3::new(4.0, 4.0, 4.0),
        [3, 3, 3],
        0.1,
    );
    let lm_input = LightmapBakeInput {
        config: LightmapBakeConfig {
            width: 16,
            height: 16,
            samples_per_texel: 8,
            max_bounces: 2,
            sky_color: [0.35, 0.55, 0.85],
            sky_energy: 0.6,
            dilation_radius_px: 1,
            denoise_enabled: true,
            ..Default::default()
        },
        triangles: lm_tris,
        lights: vec![
            LightmapLight::directional(Vec3::new(-0.3, -1.0, -0.2), [1.0, 0.96, 0.9], 2.5),
            LightmapLight::point(
                Vec3::from_array(path_sample.position),
                8.0,
                [0.4, 0.8, 1.0],
                2.0,
            ),
        ],
        probe_volume: Some(probe_vol),
    };

    let mut render_dev = WgpuRenderDevice::new_or_fallback();
    let lm_res = bake_lightmap_gpu(Some(&render_dev), &lm_input);
    let mut baked_probe_irr = [0.0_f32; 3];
    match lm_res {
        Ok(out) => {
            if out.covered_texels == 0
                || out.sh0_irradiance.len() != 256
                || out
                    .sh0_irradiance
                    .iter()
                    .any(|c| c.iter().any(|x| !x.is_finite()))
            {
                invariants_held = false;
            }
            if let Some(pv) = &out.probe_volume {
                baked_probe_irr =
                    pv.sample_irradiance(Vec3::from_array(path_sample.position), Vec3::Y);
                if baked_probe_irr.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                    invariants_held = false;
                }
            } else {
                invariants_held = false;
            }
        }
        Err(_) => invariants_held = false,
    }

    // 3. Compile all 5 .gdshader domains + validate WGSL with Naga + live wgpu::Device
    let domain_shaders = [
        (
            "spatial_pbr_light",
            ShaderType::Spatial,
            r#"
shader_type spatial;
render_mode cull_back, blend_mix, depth_draw_opaque;
uniform vec4 tint : source_color = vec4(0.85, 0.45, 0.25, 1.0);
uniform float rough : hint_range(0.05, 1.0) = 0.3;
void fragment() {
    ALBEDO = tint.rgb;
    ROUGHNESS = rough;
    METALLIC = 0.2;
}
void light() {
    float ndl = max(dot(NORMAL, LIGHT), 0.0);
    DIFFUSE_LIGHT += ALBEDO * LIGHT_COLOR * ATTENUATION * ndl;
}
"#,
        ),
        (
            "canvas_2d",
            ShaderType::CanvasItem,
            r#"
shader_type canvas_item;
uniform vec4 mod_col : source_color = vec4(1.0);
void fragment() {
    COLOR = texture(TEXTURE, UV) * mod_col;
}
"#,
        ),
        (
            "particles_compute",
            ShaderType::Particles,
            r#"
shader_type particles;
uniform float speed = 4.0;
void start() {
    VELOCITY = vec3(0.0, speed, 0.0);
    ACTIVE = true;
}
void process() {
    VELOCITY.y -= 9.8 * DELTA;
}
"#,
        ),
        (
            "sky_dome",
            ShaderType::Sky,
            r#"
shader_type sky;
uniform vec3 zenith : source_color = vec3(0.1, 0.3, 0.7);
void sky() {
    COLOR = mix(vec3(0.6, 0.75, 0.9), zenith, clamp(EYEDIR.y, 0.0, 1.0));
    ALPHA = 1.0;
}
"#,
        ),
        (
            "fog_froxel",
            ShaderType::Fog,
            r#"
shader_type fog;
uniform float density : hint_range(0.0, 2.0) = 0.25;
void fog() {
    DENSITY = density * smoothstep(0.0, -0.4, SDF);
    ALBEDO = vec3(0.7, 0.8, 0.9);
}
"#,
        ),
    ];

    for (label, expected_type, src) in domain_shaders {
        cases_executed += 1;
        match compile_gdshader(src) {
            Ok(compiled) => {
                if compiled.shader_type != expected_type || compiled.wgsl.is_empty() {
                    invariants_held = false;
                }
                if validate_wgsl_with_device(label, &compiled.wgsl, render_dev.device()).is_err() {
                    invariants_held = false;
                }
            }
            Err(_) => invariants_held = false,
        }
    }

    // 4. Clustered Forward+ HDR/CSM frame on WgpuRenderDevice informed by Curve3D/Noise/GI
    cases_executed += 1;
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 3.2, 7.5), 60.0, 1.0);
    cam.look_at(Vec3::new(0.0, 0.5, 0.0), Vec3::Y);

    let lights = vec![
        ClusteredLight3D::directional([-0.4, -1.0, -0.3], [1.0, 0.96, 0.92], 2.2, true),
        ClusteredLight3D::point(path_sample.position, [0.3, 0.75, 1.0], 3.5, 10.0, false),
        ClusteredLight3D::spot(
            [-2.5, 4.0, 2.0],
            [0.4, -1.0, -0.3],
            [1.0, 0.7, 0.3],
            4.0,
            14.0,
            0.25,
            0.55,
            false,
        ),
    ];

    let floor_cube = HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_scale_rotation_translation(
            Vec3::new(10.0, 0.4, 10.0),
            Quat::IDENTITY,
            Vec3::new(0.0, -0.2, 0.0),
        ),
        [0.65, 0.68, 0.72, 1.0],
        0.75,
        0.0,
    );
    let curve_cube = HardwareDrawItem3D::new_cube(
        1.1,
        Mat4::from_translation(Vec3::from_array(path_sample.position)),
        [0.9, 0.35, 0.2, 1.0],
        0.3,
        0.5,
    );
    let blocker_cube = HardwareDrawItem3D::new_cube(
        1.2,
        Mat4::from_translation(Vec3::new(-0.8, 0.8, 0.6)),
        [0.3, 0.5, 0.8, 1.0],
        0.5,
        0.1,
    );

    let sky_desc = SkyEnvironmentDesc::default();
    let lightmap_sh = LightmapShVolume::bake_from_lights_and_sky(
        Vec3::new(-5.0, -1.0, -5.0),
        Vec3::new(5.0, 5.0, 5.0),
        [3, 3, 3],
        &lights,
        Some(&sky_desc),
        1.0,
    );
    let gi = GiEnvironment {
        sky: sky_desc,
        sky_pmrem: PmremCubemap::from_sky(&sky_desc, 16, 5),
        probe_pmrems: Vec::new(),
        reflection_probes: vec![ReflectionProbe {
            position: Vec3::ZERO,
            extents: Vec3::splat(6.0),
            box_projection: true,
            intensity: 0.8,
            ..Default::default()
        }],
        sdf_gi: None,
        lightmap_sh: Some(lightmap_sh),
        sky_ibl_intensity: 0.35,
        ambient_color: [
            baked_probe_irr[0].min(0.25),
            baked_probe_irr[1].min(0.25),
            baked_probe_irr[2].min(0.25),
        ],
        ambient_energy: 1.0,
    };

    let scene_cfg = HardwareSceneConfig {
        shadow: ShadowConfig {
            layer_resolution: 256,
            stabilization_mode: ShadowStabilizationMode::TemporalJitterStabilized,
            ..Default::default()
        },
        gi,
        ..Default::default()
    };

    match render_dev.render_scene_clustered_hdr(
        64,
        64,
        &cam,
        &[floor_cube, curve_cube, blocker_cube],
        &lights,
        &[],
        &scene_cfg,
    ) {
        Ok(frame) => {
            if frame.rgba8.len() != 64 * 64 * 4
                || frame.hdr_rgba32f.len() != 64 * 64 * 4
                || frame.csm_cascade_count != 4
                || frame.active_lights != 3
                || !frame.lightmap_sh_enabled
                || frame.hdr_rgba32f.iter().any(|x| !x.is_finite())
            {
                invariants_held = false;
            }
            let max_luma = frame
                .hdr_rgba32f
                .chunks_exact(4)
                .map(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2])
                .fold(0.0_f32, f32::max);
            if max_luma <= 0.05 {
                invariants_held = false;
            }
        }
        Err(_) => invariants_held = false,
    }

    VerificationReceipt {
        suite_name: "godot_plus_noise_curve_lightmap_gdshader_hdr_pipeline".to_owned(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Pipeline 3: ResourceLoader DAG + ModOverlayResourceSource + PackOverlayVfs (.pck v3 + ConfigFile)
// ============================================================================

/// Verifies end-to-end integration across `foreplay-export::pck_archive` (`PckPacker` v3,
/// `PackOverlayVfs`, `GodotConfigFile`) and `foreplay-assets::{mod_vfs, resource_loader}`.
pub fn verify_godot_plus_resource_dag_mod_vfs_pck_config_pipeline() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. GodotConfigFile roundtrip
    cases_executed += 1;
    let mut cfg = GodotConfigFile::new();
    cfg.set_value(
        "application",
        "config/name",
        ConfigVariant::String("GodotPlusArena".to_owned()),
    );
    cfg.set_value(
        "rendering",
        "environment/defaults/default_clear_color",
        ConfigVariant::Color {
            r: 0.1,
            g: 0.2,
            b: 0.35,
            a: 1.0,
        },
    );
    cfg.set_value(
        "physics",
        "3d/default_gravity_vector",
        ConfigVariant::Vector3(0.0, -1.0, 0.0),
    );
    cfg.set_value(
        "input",
        "tags",
        ConfigVariant::PackedStringArray(vec!["jump".into(), "shoot".into()]),
    );
    let cfg_text = cfg.encode_to_text();
    match GodotConfigFile::parse(&cfg_text) {
        Ok(parsed) => {
            if parsed != cfg {
                eprintln!("[P3.1] GodotConfigFile mismatch: parsed={parsed:?} vs cfg={cfg:?}");
                invariants_held = false;
            }
        }
        Err(e) => {
            eprintln!("[P3.1err] GodotConfigFile parse err={e:?}");
            invariants_held = false;
        }
    }

    // 2. Pack v3 base + DLC patch .pck -> PackOverlayVfs
    cases_executed += 1;
    let mut leaf_scene = IrScene::new("SharedLeaf");
    let leaf_root = IrNode {
        id: NodeId::new(1, 1).expect("valid NodeId"),
        name: "LeafMesh".to_owned(),
        class_name: "MeshInstance3D".to_owned(),
        parent: None,
        instance_scene: None,
        properties: BTreeMap::from([("tag".to_owned(), IrValue::String("base".to_owned()))]),
        groups: vec![],
    };
    leaf_scene.nodes.insert(leaf_root.id, leaf_root.clone());
    let base_leaf_fscn = leaf_scene.to_fscn_string().into_bytes();

    let mut dlc_leaf_scene = leaf_scene;
    if let Some(n) = dlc_leaf_scene.nodes.get_mut(&leaf_root.id) {
        n.properties
            .insert("tag".to_owned(), IrValue::String("dlc_patched".to_owned()));
    }
    let dlc_leaf_fscn = dlc_leaf_scene.to_fscn_string().into_bytes();

    let root_manifest = br#"{"type":"Json","dependencies":["res://dag/left.json","res://dag/right.json"],"resident_bytes":128}"#.to_vec();
    let left_manifest =
        br#"{"type":"Json","dependencies":["res://dag/leaf.fscn"],"resident_bytes":64}"#.to_vec();
    let right_manifest =
        br#"{"type":"Json","dependencies":["res://dag/leaf.fscn"],"resident_bytes":64}"#.to_vec();

    let mut base_packer = PckPacker::new(PckPackOptions {
        format_version: PckFormatVersion::V3,
        engine_version: [4, 5, 1],
        alignment: 64,
        relative_filebase: true,
        sparse_bundle: false,
    });
    let _ = base_packer.add_file_bytes("res://project.godot", cfg_text.as_bytes().to_vec());
    let _ = base_packer.add_file_bytes("res://dag/root.json", root_manifest);
    let _ = base_packer.add_file_bytes("res://dag/left.json", left_manifest);
    let _ = base_packer.add_file_bytes("res://dag/right.json", right_manifest);
    let _ = base_packer.add_file_bytes("res://dag/leaf.fscn", base_leaf_fscn);
    let _ = base_packer.add_file_bytes("res://obsolete.bin", b"old".to_vec());
    let base_pck = base_packer.flush_to_bytes().expect("base pck flush");

    let mut dlc_packer = PckPacker::new(PckPackOptions {
        format_version: PckFormatVersion::V3,
        engine_version: [4, 5, 1],
        alignment: 64,
        relative_filebase: true,
        sparse_bundle: true,
    });
    let _ = dlc_packer.add_file_bytes("res://dag/leaf.fscn", dlc_leaf_fscn);
    let _ = dlc_packer.add_removal_tombstone("res://obsolete.bin");
    let dlc_pck = dlc_packer.flush_to_bytes().expect("dlc pck flush");

    let mut pck_vfs = PackOverlayVfs::new();
    let s0 = pck_vfs.load_resource_pack_bytes("base.pck", base_pck, true, 0);
    let s1 = pck_vfs.load_resource_pack_bytes("dlc.pck", dlc_pck, true, 0);
    if s0.is_err() || s1.is_err() || pck_vfs.file_exists("res://obsolete.bin") {
        eprintln!(
            "[P3.2a] s0={s0:?} s1={s1:?} obsolete_exists={}",
            pck_vfs.file_exists("res://obsolete.bin")
        );
        invariants_held = false;
    }
    if let Err(e) = pck_vfs.verify_all() {
        eprintln!("[P3.2b] verify_all err={e:?}");
        invariants_held = false;
    }
    match pck_vfs
        .read_file("res://project.godot")
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .and_then(|txt| GodotConfigFile::parse(&txt).ok())
    {
        Some(restored_cfg) => {
            if restored_cfg != cfg {
                eprintln!("[P3.2c] restored_cfg != cfg");
                invariants_held = false;
            }
        }
        None => {
            eprintln!("[P3.2d] failed to read/parse res://project.godot");
            invariants_held = false;
        }
    }

    // 3. Bridge PackOverlayVfs -> ModOverlayVfs -> ModOverlayResourceSource -> ResourceLoader DAG
    cases_executed += 1;
    let mut mod_layer = ModLayer::new("pck_hydrated_overlay");
    for path in pck_vfs.list_files() {
        let res_path = format!("res://{path}");
        if let Ok(bytes) = pck_vfs.read_file(&res_path) {
            let _ = mod_layer.insert_file(&res_path, bytes);
        }
    }
    let mod_vfs = ModOverlayVfs::from_layers([mod_layer]).expect("mod vfs");
    let source = Arc::new(ModOverlayResourceSource::new(Arc::new(RwLock::new(
        mod_vfs,
    ))));
    let loader = ResourceLoader::with_config(
        source as Arc<dyn ResourceSource>,
        ResourceLoaderConfig {
            worker_threads: 2,
            budget: ResidencyBudget::with_watermarks(64 * 1024, 48 * 1024, 32 * 1024),
            default_priority: LoadPriority::High,
        },
    );
    // Default loaders already include FscnFormatLoader, JsonManifestFormatLoader, and RawBytesFormatLoader
    // (note: register_format_loader prepends at index 0, so do not re-register RawBytesFormatLoader last).
    loader.register_format_loader(Arc::new(FscnFormatLoader) as Arc<dyn ResourceFormatLoader>);
    loader.register_format_loader(Arc::new(JsonManifestFormatLoader) as Arc<dyn ResourceFormatLoader>);

    match loader.ensure_uid("res://dag/root.json") {
        Ok(uid) => {
            let handle = loader
                .load_threaded_request(&uid, LoadPriority::High)
                .expect("threaded request");
            match handle.wait() {
                Ok(guard) => {
                    if guard.canonical_path != "res://dag/root.json" {
                        eprintln!("[P3.3a] canonical_path={}", guard.canonical_path);
                        invariants_held = false;
                    }
                    if loader.load_threaded_get_status("res://dag/root.json", None)
                        != ThreadLoadStatus::Loaded(1.0)
                    {
                        eprintln!(
                            "[P3.3b] status={:?}",
                            loader.load_threaded_get_status("res://dag/root.json", None)
                        );
                        invariants_held = false;
                    }
                }
                Err(e) => {
                    eprintln!("[P3.3c] handle.wait err={e:?}");
                    invariants_held = false;
                }
            }
        }
        Err(e) => {
            eprintln!("[P3.3d] ensure_uid err={e:?}");
            invariants_held = false;
        }
    }

    // Verify diamond leaf loaded with DLC patched tag and topological order
    match loader.topological_order("res://dag/root.json") {
        Ok(topo) => {
            if topo.len() != 4 || topo.first().map(String::as_str) != Some("res://dag/leaf.fscn") {
                eprintln!("[P3.3e] topo={topo:?}");
                invariants_held = false;
            }
        }
        Err(e) => {
            eprintln!("[P3.3f] topological_order err={e:?}");
            invariants_held = false;
        }
    }
    match loader.load_threaded_get("res://dag/leaf.fscn") {
        Ok(leaf_guard) => {
            if let Some(scene) = leaf_guard.payload.as_scene() {
                let tag = scene
                    .nodes
                    .values()
                    .next()
                    .and_then(|n| n.properties.get("tag"));
                if tag != Some(&IrValue::String("dlc_patched".to_owned())) {
                    eprintln!("[P3.3g] leaf tag={tag:?}");
                    invariants_held = false;
                }
            } else {
                eprintln!("[P3.3h] leaf payload not scene");
                invariants_held = false;
            }
        }
        Err(e) => {
            eprintln!("[P3.3i] load_threaded_get err={e:?}");
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "godot_plus_resource_dag_mod_vfs_pck_config_pipeline".to_owned(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Pipeline 4: SceneMultiplayer + AudioServer (15 Effects, ReverbZones, Interactive) + XRServer
// ============================================================================

/// Verifies end-to-end integration across `foreplay-net::godot_multiplayer`,
/// `foreplay-audio::{AudioServer, AcousticReverbZoneBlender, AudioStreamInteractive}`,
/// and `foreplay-platform::xr_server`.
pub fn verify_godot_plus_multiplayer_audio_xr_pipeline() -> VerificationReceipt {
    let mut cases_executed = 0usize;
    let mut invariants_held = true;

    // 1. SceneMultiplayer: Spawner + @rpc + MultiplayerSynchronizer rollback
    cases_executed += 1;
    let mut server = SceneMultiplayer::new(SERVER_PEER_ID, "/root/Arena");
    let mut client = SceneMultiplayer::new(2, "/root/Arena");
    if server.connect_peer(2).is_err() || client.connect_peer(SERVER_PEER_ID).is_err() {
        invariants_held = false;
    }

    server
        .spawner
        .add_spawnable_scene("res://actors/xr_player.fscn", Some(8));
    client
        .spawner
        .add_spawnable_scene("res://actors/xr_player.fscn", Some(8));

    let mut sync_cfg = SceneReplicationConfig::new();
    let _ = sync_cfg.add_property(ReplicatedPropertyConfig::new(
        "position",
        true,
        ReplicationMode::Always,
        PropertyQuantization::QuantizedVec3 {
            min: [-50.0, -50.0, -50.0],
            max: [50.0, 50.0, 50.0],
            bits_per_axis: 16,
        },
    ));
    let _ = sync_cfg.add_property(ReplicatedPropertyConfig::new(
        "rotation",
        true,
        ReplicationMode::OnChange,
        PropertyQuantization::Smallest3Quat48,
    ));
    let _ = sync_cfg.add_property(ReplicatedPropertyConfig::new(
        "health",
        true,
        ReplicationMode::OnChange,
        PropertyQuantization::Exact,
    ));

    let spawned = server
        .spawn_synchronized_entity(
            "res://actors/xr_player.fscn",
            SERVER_PEER_ID,
            IrValue::I64(2),
            vec![
                ("position".to_owned(), IrValue::Vec3([0.0, 1.0, 0.0])),
                ("rotation".to_owned(), IrValue::Quat([0.0, 0.0, 0.0, 1.0])),
                ("health".to_owned(), IrValue::I64(100)),
            ],
            Some(sync_cfg.clone()),
        )
        .expect("spawn synchronized entity");
    let obj_id = spawned.object_id;

    let snap_bytes = server
        .spawner
        .encode_late_joiner_snapshot(2, &server.synchronizers)
        .expect("snapshot");
    if client
        .join_from_snapshot(SERVER_PEER_ID, &snap_bytes, &sync_cfg)
        .is_err()
    {
        invariants_held = false;
    }

    // Register @rpc on both peers
    let rpc_cfg = RpcConfig::new(
        "sync_emote",
        RpcMode::AnyPeer,
        RpcTransferMode::Reliable,
        true,
        0,
    );
    let _ = server.rpc.register_rpc(obj_id, rpc_cfg.clone());
    let _ = client.rpc.register_rpc(obj_id, rpc_cfg);
    if let Ok(deliveries) = client.rpc.call_rpc(
        obj_id,
        TARGET_PEER_BROADCAST,
        "sync_emote",
        vec![IrValue::String("wave".to_owned())],
    ) {
        if client.rpc.drain_local_inbox().len() != 1 {
            invariants_held = false;
        }
        if let Some(remote) = deliveries.iter().find(|d| !d.is_local) {
            if server.rpc.receive_rpc(2, &remote.wire_bytes).is_err() {
                invariants_held = false;
            }
        } else {
            invariants_held = false;
        }
    } else {
        invariants_held = false;
    }

    // Rollback check on MultiplayerSynchronizer
    if let Some(srv_sync) = server.synchronizers.get_mut(&obj_id) {
        srv_sync.record_rollback_snapshot(1);
        let _ = srv_sync.set_property("position", IrValue::Vec3([2.0, 1.0, 0.0]));
        let _ = srv_sync.set_property("health", IrValue::I64(80));
        srv_sync.record_rollback_snapshot(2);
        let tx2 = srv_sync
            .step_sync(2, 1.0 / 60.0, &[2])
            .expect("tick 2 sync");
        if let Some(pkt) = tx2.first()
            && let Some(cli_sync) = client.synchronizers.get_mut(&obj_id)
        {
            let _ = cli_sync.apply_sync_packet(SERVER_PEER_ID, &pkt.wire_bytes);
        }
        // Misprediction on tick 3 -> rewind to tick 2
        let _ = srv_sync.set_property("position", IrValue::Vec3([9.0, 1.0, 0.0]));
        let _ = srv_sync.set_property("health", IrValue::I64(25));
        srv_sync.record_rollback_snapshot(3);
        if srv_sync.rollback_to_tick(2).is_err() {
            invariants_held = false;
        }
        if srv_sync.get_property("health") != Some(&IrValue::I64(80)) {
            invariants_held = false;
        }
        // Unknown tick fails cleanly
        if !matches!(
            srv_sync.rollback_to_tick(999),
            Err(MultiplayerError::NoRollbackSnapshot(999))
        ) {
            invariants_held = false;
        }
    } else {
        invariants_held = false;
    }

    // 2. AudioServer: all 15 effects + AudioStreamInteractive + AcousticReverbZone + mix_spatial_scene
    cases_executed += 1;
    let all_15_effects = [
        "AudioEffectReverb",
        "AudioEffectEQ",
        "AudioEffectCompressor",
        "AudioEffectDelay",
        "AudioEffectPitchShift",
        "AudioEffectPhaser",
        "AudioEffectLowPassFilter",
        "AudioEffectBandPassFilter",
        "AudioEffectHighPassFilter",
        "AudioEffectChorus",
        "AudioEffectAmplify",
        "AudioEffectCapture",
        "AudioEffectStereoEnhance",
        "AudioEffectLimiter",
        "AudioEffectSpectrumAnalyzer",
    ];
    let mut audio_server = AudioServer::new();
    let probe_wave: Vec<[f32; 2]> = (0..1024)
        .map(|i| {
            let s = (std::f32::consts::TAU * 440.0 * (i as f32) / 48_000.0).sin() * 0.4;
            [s, s]
        })
        .collect();
    for eff_name in all_15_effects {
        if let Some(mut eff) = AudioServer::create_effect_by_class_name(eff_name) {
            let mut buf = probe_wave.clone();
            eff.process_block(&mut buf);
            if buf.iter().any(|f| !f[0].is_finite() || !f[1].is_finite()) {
                invariants_held = false;
            }
            if !audio_server.add_bus_effect_by_class_name(AudioBusKind::Sfx, eff_name) {
                invariants_held = false;
            }
        } else {
            invariants_held = false;
        }
    }
    if audio_server.bus_effect_count(AudioBusKind::Sfx) != 15 {
        invariants_held = false;
    }
    let master_capture = AudioEffectCapture::new(0.5, 48_000.0);
    let capture_ring = master_capture.ring_buffer();
    audio_server.add_bus_effect(AudioBusKind::Master, Box::new(master_capture));

    // Interactive music stream with synchronized multi-stem clip -> quantized NextBeat switch
    let stem_a: Arc<Vec<[f32; 2]>> = Arc::new(
        (0..48_000)
            .map(|i| {
                let s = (std::f32::consts::TAU * 220.0 * (i as f32) / 48_000.0).sin() * 0.35;
                [s, s]
            })
            .collect(),
    );
    let stem_b: Arc<Vec<[f32; 2]>> = Arc::new(
        (0..48_000)
            .map(|i| {
                let s = (std::f32::consts::TAU * 660.0 * (i as f32) / 48_000.0).sin() * 0.35;
                [s, s]
            })
            .collect(),
    );
    let mut sync_music = AudioStreamSynchronized::new(48_000).expect("sync stream");
    let _ = sync_music.add_stream("bass", stem_a, 0.0);
    let mut interactive = AudioStreamInteractive::new(48_000, 120.0, 4).expect("interactive");
    let c0 = interactive
        .add_clip(InteractiveClip::from_synchronized("explore", sync_music))
        .expect("clip 0");
    let c1 = interactive
        .add_clip(InteractiveClip::from_buffer("combat", stem_b))
        .expect("clip 1");
    interactive.add_transition(
        ClipSelector::Clip(c0),
        ClipSelector::Clip(c1),
        TransitionRule {
            from_time: TransitionFromTime::NextBeat,
            to_time: TransitionToTime::Start,
            fade_mode: FadeMode::Cross,
            fade_beats: 0.25,
            fade_curve: FadeCurveShape::EqualPower,
            filler_clip: None,
            hold_previous: false,
        },
    );
    let _ = interactive.start_clip(c0);
    let sched = interactive.switch_to_clip(c1).expect("schedule switch");
    let mut music_block = vec![[0.0_f32; 2]; 25_000];
    interactive.render_block(&mut music_block);
    // At 120 BPM @ 48 kHz, beat 1 is sample 24,000 -> after 25,000 samples transition must have triggered
    if sched.trigger_sample != 24_000 || interactive.current_clip_index() != Some(c1) {
        invariants_held = false;
    }

    // Mix spatial SFX + interactive music + AcousticReverbZoneBlender
    let mut reverb_zones = AcousticReverbZoneBlender::new(48_000.0);
    reverb_zones.smoothing_time_secs = 0.0;
    reverb_zones.add_zone(
        AcousticReverbZone::sphere("Cavern", "ReverbCavern", Vec3::ZERO, 12.0, 2.5)
            .with_reverb_params(2, 0.65, 0.85, 0.35),
    );
    let listener = AudioListener3D::default();
    let mut sfx_player = AudioStreamPlayer3D::new();
    sfx_player.position = Vec3::new(3.5, 0.0, 0.0);
    sfx_player.doppler_tracking = true;
    sfx_player.velocity = Vec3::new(-25.0, 0.0, 0.0);
    let mut music_player = AudioStreamPlayer3D::new();
    music_player.position = Vec3::new(0.0, 0.0, -1.0);

    let mut out_master = vec![[0.0_f32; 2]; 1024];
    let mut sources = [
        SpatialSceneSource {
            player: &mut sfx_player,
            bus: AudioBusKind::Sfx,
            input_frames: &probe_wave,
        },
        SpatialSceneSource {
            player: &mut music_player,
            bus: AudioBusKind::Music,
            input_frames: &music_block[..1024],
        },
    ];
    let mix_report = audio_server.mix_spatial_scene(
        &listener,
        &mut sources,
        &mut reverb_zones,
        48_000.0,
        &mut out_master,
    );
    if mix_report.frames_mixed != 1024
        || mix_report.reverb_state.primary_bus.as_deref() != Some("ReverbCavern")
        || !mix_report.master_vu.peak_left_db.is_finite()
        || out_master
            .iter()
            .any(|f| !f[0].is_finite() || !f[1].is_finite())
        || capture_ring.available_read() != 1024
    {
        invariants_held = false;
    }

    // 3. XRServer: Stereo views, foveation, 26-joint hand tracking, OpenXR actions -> InputServer & haptics
    cases_executed += 1;
    let mut xr = XRServer::new();
    if xr
        .add_interface(Box::new(SimulatedOpenXrInterface::default()), true)
        .is_err()
    {
        invariants_held = false;
    }
    if xr.initialize_primary_interface().is_err() {
        invariants_held = false;
    }
    xr.set_tracking_origin(TrackingOrigin::LocalFloor, None);
    let _ = xr.set_ipd_meters(0.064);
    xr.head_pose = XRPose {
        name: "head".to_owned(),
        transform: XrTransform::new([0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0]),
        linear_velocity: [1.0, 0.0, 0.0],
        ..Default::default()
    };
    let [left_eye, right_eye] =
        xr.compute_stereo_views(0.011, 0.05, 500.0, DepthRange::ReverseZeroToOne);
    let ipd_sep =
        (right_eye.eye_world_pose.position[0] - left_eye.eye_world_pose.position[0]).abs();
    if (ipd_sep - 0.064).abs() > 1e-3 {
        invariants_held = false;
    }

    let fov_mask =
        FoveationProfile::new(FoveationLevel::High, true).generate_vrs_mask(16, 16, None);
    if fov_mask.rates.len() != 256 || fov_mask.full_res_tile_count() == 0 {
        invariants_held = false;
    }

    let mut action_set = XrActionSet::new("gameplay", 0);
    action_set.add_action(XrActionSpec::new("trigger_fire", XrActionType::Float));
    xr.register_action_set(action_set);
    xr.register_interaction_profile(XrInteractionProfile::oculus_touch_default());
    xr.activate_interaction_profile(
        XrHandSide::Right,
        "/interaction_profiles/oculus/touch_controller",
    );
    let _ = xr.set_action_value(
        "gameplay",
        "trigger_fire",
        Some(XrHandSide::Right),
        XrActionValue::Float(0.9),
    );

    let mut input_server = InputServer::default();
    xr.sync_inputs_to_server(&mut input_server);
    let _ = xr.trigger_haptic_pulse(XrHandSide::Right, "haptic", 160.0, 0.7, 0.05);
    let haptics = xr.tick_haptics(0.016);
    if haptics[1].is_none() {
        invariants_held = false;
    }

    *xr.hand_tracker_mut(XrHandSide::Right) = XRHandTracker::synthetic_pose(
        XrHandSide::Right,
        [0.0, 0.0, -0.3],
        [0.85, 0.85, 0.9, 0.9, 0.9],
        true,
    );
    let pinch = xr
        .hand_tracker(XrHandSide::Right)
        .pinch_strength(XrFinger::Index);
    let grip = xr.hand_tracker(XrHandSide::Right).grip_strength();
    if !pinch.is_finite() || !grip.is_finite() || pinch < 0.5 || grip < 0.5 {
        invariants_held = false;
    }

    VerificationReceipt {
        suite_name: "godot_plus_multiplayer_audio_xr_pipeline".to_owned(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Fuzzing Checkers (Reusable by Both `proptest!` & Suite Receipts)
// ============================================================================

/// Fuzzes `bake_navmesh`, `CsgBrush::from_primitive(CustomMesh)`, `build_lightmap_bvh`,
/// `bake_lightmap_cpu`, and `RapierSpace3D` with random degenerate, collinear, duplicate,
/// and zero-area triangles (plus mixed non-finite coordinates).
pub fn check_degenerate_triangles_resilience(tris: &[[[f32; 3]; 3]]) -> Result<(), String> {
    let mut flat_verts = Vec::with_capacity(tris.len() * 3);
    let mut tri_indices = Vec::with_capacity(tris.len());
    let mut u32_indices = Vec::with_capacity(tris.len() * 3);
    let mut nav_geo = NavGeometryInput::new();

    for (idx, tri) in tris.iter().enumerate() {
        let base = idx * 3;
        for &v in tri {
            flat_verts.push(v);
        }
        tri_indices.push([base, base + 1, base + 2]);
        u32_indices.push(base as u32);
        u32_indices.push((base + 1) as u32);
        u32_indices.push((base + 2) as u32);
    }
    nav_geo.add_mesh(&flat_verts, &tri_indices);

    // 1. bake_navmesh must never panic
    let nav_cfg = NavBakeConfig {
        cell_size: 0.5,
        cell_height: 0.25,
        ..Default::default()
    };
    let nav_res = catch_unwind(AssertUnwindSafe(|| bake_navmesh(&nav_geo, &nav_cfg)));
    if nav_res.is_err() {
        return Err("bake_navmesh panicked on degenerate triangles".to_owned());
    }

    // 2. CSG CustomMesh conversion + boolean must never panic
    let csg_mesh = CsgMesh {
        positions: flat_verts.clone(),
        normals: vec![[0.0, 1.0, 0.0]; flat_verts.len()],
        uvs: vec![[0.0, 0.0]; flat_verts.len()],
        indices: u32_indices.clone(),
        triangle_materials: vec![0; tris.len()],
    };
    let csg_res = catch_unwind(AssertUnwindSafe(|| {
        let prim = CsgPrimitive::CustomMesh(csg_mesh);
        csg_boolean(
            &prim,
            Mat4::IDENTITY,
            &CsgPrimitive::Box {
                size: Vec3::splat(1.0),
            },
            Mat4::IDENTITY,
            CsgOperation::Union,
        )
    }));
    if csg_res.is_err() {
        return Err("csg_boolean panicked on degenerate triangles".to_owned());
    }

    // 3. Lightmap BVH + CPU bake must never panic and must output finite texels
    let lm_tris: Vec<LightmapTriangle> = tris
        .iter()
        .map(|t| {
            LightmapTriangle::new(
                [Vec3::from(t[0]), Vec3::from(t[1]), Vec3::from(t[2])],
                [Vec3::Y; 3],
                [Vec2::ZERO, Vec2::new(0.5, 0.0), Vec2::new(0.0, 0.5)],
                0,
                [0.5; 3],
                [0.0; 3],
                false,
            )
        })
        .collect();
    let lm_res = catch_unwind(AssertUnwindSafe(|| {
        let _bvh = build_lightmap_bvh(lm_tris.clone());
        let input = LightmapBakeInput {
            config: LightmapBakeConfig {
                width: 4,
                height: 4,
                samples_per_texel: 2,
                max_bounces: 1,
                dilation_radius_px: 0,
                denoise_enabled: false,
                ..Default::default()
            },
            triangles: lm_tris,
            lights: vec![LightmapLight::default()],
            probe_volume: None,
        };
        bake_lightmap_cpu(&input)
    }));
    match lm_res {
        Err(_) => return Err("lightmap bake panicked on degenerate triangles".to_owned()),
        Ok(out) => {
            if out
                .sh0_irradiance
                .iter()
                .any(|c| c.iter().any(|x| !x.is_finite()))
            {
                return Err("lightmap bake produced non-finite SH0 irradiance".to_owned());
            }
        }
    }

    // 4. RapierSpace3D TriMesh collider with finite degenerate triangles must never panic
    let finite_verts: Vec<Vec3> = flat_verts
        .iter()
        .map(|v| {
            if v.iter().all(|c| c.is_finite()) {
                Vec3::new(
                    v[0].clamp(-1e3, 1e3),
                    v[1].clamp(-1e3, 1e3),
                    v[2].clamp(-1e3, 1e3),
                )
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    let tri_list: Vec<[u32; 3]> = tri_indices
        .iter()
        .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
        .collect();
    let rapier_res = catch_unwind(AssertUnwindSafe(|| {
        let mut space = RapierSpace3D::new();
        let id = NodeId::new(901, 1).expect("valid NodeId");
        space.add_rigid_body(
            id,
            &RigidBodyConfig3D {
                body_type: BodyType::Fixed,
                ..Default::default()
            },
        );
        space.add_collider(
            id,
            ShapeConfig3D::TriMesh {
                vertices: finite_verts,
                indices: tri_list,
            },
            0.0,
            0.5,
            1,
            1,
        );
        space.step(1.0 / 60.0);
    }));
    if rapier_res.is_err() {
        return Err("RapierSpace3D panicked on degenerate TriMesh".to_owned());
    }

    Ok(())
}

/// Fuzzes `CharacterBody3D::move_and_slide_rapier`, `NavCrowdManager::step`,
/// `AudioStreamPlayer3D::process_spatial_frame`, and `XRServer::predict_head_world_pose`
/// with `NaN`, `+Inf`, `-Inf`, subnormal, and extreme velocities.
pub fn check_nan_inf_velocities_resilience(vel: [f32; 3], dt: f32) -> Result<(), String> {
    let v = Vec3::from(vel);

    // 1. CharacterBody3D::move_and_slide_rapier guards non-finite velocity & keeps position finite
    let mut space = RapierSpace3D::new();
    let floor_id = NodeId::new(910, 1).expect("valid NodeId");
    space.add_rigid_body(
        floor_id,
        &RigidBodyConfig3D {
            body_type: BodyType::Fixed,
            ..Default::default()
        },
    );
    space.add_collider(
        floor_id,
        ShapeConfig3D::WorldBoundaryPlane {
            normal: Vec3::Y,
            d: 0.0,
        },
        0.0,
        0.5,
        1,
        1,
    );
    let mut body = CharacterBody3D::new(
        NodeId::new(911, 1).expect("valid NodeId"),
        Vec3::new(0.0, 1.0, 0.0),
        Collider3D::Sphere { radius: 0.4 },
    );
    body.velocity = v;
    let body_res = catch_unwind(AssertUnwindSafe(|| {
        body.move_and_slide_rapier(dt, &mut space);
    }));
    if body_res.is_err() {
        return Err(
            "CharacterBody3D::move_and_slide_rapier panicked on non-finite velocity".to_owned(),
        );
    }
    if !body.position.is_finite() {
        return Err(format!(
            "CharacterBody3D position corrupted to {:?} under velocity {:?}",
            body.position, vel
        ));
    }

    // 2. NavCrowdManager::step must never panic under NaN/Inf velocities
    let mut crowd = NavCrowdManager::new();
    let mut ag = CrowdAgent::new(1, Vec3::ZERO, 0.4, 3.0);
    ag.velocity = v;
    ag.preferred_velocity = v;
    crowd.add_agent(ag);
    let crowd_res = catch_unwind(AssertUnwindSafe(|| {
        crowd.step(dt);
    }));
    if crowd_res.is_err() {
        return Err("NavCrowdManager::step panicked on non-finite velocity".to_owned());
    }

    // 3. AudioStreamPlayer3D must sanitize non-finite Doppler velocity and output finite PCM
    let listener = AudioListener3D {
        velocity: v,
        ..Default::default()
    };
    let mut player = AudioStreamPlayer3D::new();
    player.position = Vec3::new(3.0, 0.0, 0.0);
    player.doppler_tracking = true;
    player.velocity = v;
    let frame = player.process_spatial_frame(&listener, [vel[0], vel[1]]);
    if !frame.left.is_finite() || !frame.right.is_finite() {
        return Err(format!(
            "AudioStreamPlayer3D leaked non-finite sample ({}, {}) for vel={vel:?}",
            frame.left, frame.right
        ));
    }

    // 4. XRServer::predict_head_world_pose must never panic under NaN/Inf angular/linear velocity
    let mut xr = XRServer::new();
    xr.head_pose.linear_velocity = vel;
    xr.head_pose.angular_velocity = vel;
    let xr_res = catch_unwind(AssertUnwindSafe(|| xr.predict_head_world_pose(dt)));
    match xr_res {
        Err(_) => return Err("XRServer::predict_head_world_pose panicked".to_owned()),
        Ok(pose) => {
            if !pose.transform.orientation.iter().all(|c| c.is_finite()) {
                return Err("XRServer predicted orientation became non-finite".to_owned());
            }
        }
    }

    Ok(())
}

/// Input tuple `(shape_idx, position, extents, density, anisotropy)` for [`check_overlapping_fog_and_decals_stress`].
pub type FogVolumeSpec = (u8, [f32; 3], [f32; 3], f32, f32);

/// Input tuple `(position, extents, albedo_rgba, blend)` for [`check_overlapping_fog_and_decals_stress`].
pub type PbrDecalSpec = ([f32; 3], [f32; 3], [f32; 4], f32);

/// Fuzzes overlapping `FogVolumeDesc` (all 4 shapes + clearing densities) and overlapping
/// `PbrDecalDesc` OBBs, checking transmittance bounds `[0, 1]`, non-negative in-scatter,
/// bounded roughness/metallic, and normalized normals.
pub fn check_overlapping_fog_and_decals_stress(
    volumes_spec: &[FogVolumeSpec],
    decals_spec: &[PbrDecalSpec],
) -> Result<(), String> {
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.5, 6.0), 60.0, 1.0);
    cam.look_at(Vec3::ZERO, Vec3::Y);

    let mut fog_input = VolumetricFogInput::from_camera(
        &cam,
        FroxelGridConfig {
            grid_dims: [8, 6, 8],
            near: 0.25,
            far: 40.0,
            temporal_blend: 0.0,
            jitter_strength: 0.0,
            ..Default::default()
        },
    );
    fog_input.lights.push(FogLightDesc::directional(
        Vec3::new(-0.3, -1.0, -0.4),
        [1.0; 3],
        2.0,
    ));
    for &(shape_tag, pos, ext, density, g) in volumes_spec.iter().take(12) {
        let half = Vec3::new(
            ext[0].abs().clamp(0.2, 8.0),
            ext[1].abs().clamp(0.2, 8.0),
            ext[2].abs().clamp(0.2, 8.0),
        );
        let center = Vec3::new(
            pos[0].clamp(-12.0, 12.0),
            pos[1].clamp(-6.0, 6.0),
            pos[2].clamp(-12.0, 12.0),
        );
        let mut vol = match shape_tag % 4 {
            0 => {
                FogVolumeDesc::box_volume(center, half, density.clamp(-1.0, 3.0), [0.8, 0.85, 0.9])
            }
            1 => FogVolumeDesc::ellipsoid(center, half, density.clamp(-1.0, 3.0), [0.7, 0.8, 0.95]),
            2 => FogVolumeDesc::cone(center, half, density.clamp(-1.0, 3.0), [0.9, 0.75, 0.6]),
            _ => FogVolumeDesc::world(density.clamp(0.0, 0.5), [0.7, 0.78, 0.88], 0.0, 0.2, g),
        };
        vol.anisotropy_g = g.clamp(-0.98, 0.98);
        fog_input.volumes.push(vol);
    }

    let fog_out = evaluate_volumetric_fog_cpu(&fog_input);
    for px in &fog_out.integrated_froxels {
        if px.iter().any(|x| !x.is_finite()) {
            return Err("volumetric fog produced non-finite froxel".to_owned());
        }
        if px[0] < -1e-4 || px[1] < -1e-4 || px[2] < -1e-4 {
            return Err(format!("volumetric fog produced negative radiance: {px:?}"));
        }
        if px[3] < -1e-4 || px[3] > 1.0 + 1e-4 {
            return Err(format!(
                "volumetric fog transmittance out of [0,1]: {}",
                px[3]
            ));
        }
    }

    let mut dec_input = ClusteredDecalsInput::from_camera(
        &cam,
        DecalClusterConfig {
            width: 16,
            height: 16,
            cluster_dims: [4, 4, 4],
            max_decals_per_cluster: 16,
            ..Default::default()
        },
    );
    for px in 0..dec_input.surfaces.len() {
        dec_input.depth_ndc[px] = 0.5;
        dec_input.surfaces[px] = ClusteredDecalSurface::opaque(
            Vec3::Y,
            [0.5, 0.5, 0.5, 1.0],
            1.0,
            0.5,
            0.1,
            [0.0; 3],
            1,
        );
    }
    for &(pos, size, albedo, mix) in decals_spec.iter().take(16) {
        let mut dec = PbrDecalDesc::new(
            Vec3::new(
                pos[0].clamp(-6.0, 6.0),
                pos[1].clamp(-6.0, 6.0),
                pos[2].clamp(-6.0, 6.0),
            ),
            Vec3::new(
                size[0].abs().clamp(0.2, 6.0),
                size[1].abs().clamp(0.2, 6.0),
                size[2].abs().clamp(0.2, 6.0),
            ),
            [
                albedo[0].clamp(0.0, 1.0),
                albedo[1].clamp(0.0, 1.0),
                albedo[2].clamp(0.0, 1.0),
                albedo[3].clamp(0.0, 1.0),
            ],
        );
        dec.albedo_mix = mix.clamp(0.0, 1.0);
        dec.normal_mix = mix.clamp(0.0, 1.0);
        dec.orm_mix = mix.clamp(0.0, 1.0);
        dec_input.decals.push(dec);
    }

    let dec_out = evaluate_clustered_decals_cpu(&dec_input);
    for surf in &dec_out.shaded_surfaces {
        let rough = surf.orm_and_mask[1];
        let metal = surf.orm_and_mask[2];
        if !rough.is_finite()
            || !metal.is_finite()
            || !(0.039..=1.001).contains(&rough)
            || !(-0.001..=1.001).contains(&metal)
            || surf.normal_and_valid.iter().any(|x| !x.is_finite())
            || surf.albedo.iter().any(|x| !x.is_finite())
        {
            return Err("clustered decal evaluation produced invalid surface output".to_owned());
        }
    }

    Ok(())
}

/// Fuzzes `shader::compile_gdshader` with arbitrary text across all 5 shader domains;
/// must NEVER panic, and every `Ok(compiled)` output must pass full Naga WGSL validation.
pub fn check_random_gdshader_fuzz(domain_idx: u8, body: &str) -> Result<(), String> {
    let header = match domain_idx % 6 {
        0 => "shader_type spatial;\n",
        1 => "shader_type canvas_item;\n",
        2 => "shader_type particles;\n",
        3 => "shader_type sky;\n",
        4 => "shader_type fog;\n",
        _ => "",
    };
    let full = format!("{header}{body}");
    let res = catch_unwind(AssertUnwindSafe(|| compile_gdshader(&full)));
    match res {
        Err(_) => Err(format!("compile_gdshader panicked on fuzz input: {full:?}")),
        Ok(Err(_)) => Ok(()),
        Ok(Ok(compiled)) => {
            validate_wgsl_with_device("proptest_gdshader_fuzz", &compiled.wgsl, None)
        }
    }
}

/// Fuzzes `.pck` v2/v3 archives and `PackOverlayVfs` under arbitrary byte/bit-flip tampering:
/// must never panic and must never return unverified corrupted bytes.
pub fn check_pck_bitflip_tamper_fuzz(
    v3: bool,
    payload: &[u8],
    flip_offset_seed: usize,
    flip_bit: u8,
) -> Result<(), String> {
    let version = if v3 {
        PckFormatVersion::V3
    } else {
        PckFormatVersion::V2
    };
    let mut packer = PckPacker::new(PckPackOptions {
        format_version: version,
        engine_version: [4, 5, 1],
        alignment: 32,
        relative_filebase: true,
        sparse_bundle: false,
    });
    let actual_payload = if payload.is_empty() {
        b"default_asset_payload".to_vec()
    } else {
        payload.to_vec()
    };
    packer
        .add_file_bytes("res://data/payload.bin", actual_payload.clone())
        .map_err(|e| format!("pack failed: {e}"))?;
    let packed = packer
        .flush_to_bytes()
        .map_err(|e| format!("flush failed: {e}"))?;

    if packed.is_empty() {
        return Err("packed archive was empty".to_owned());
    }
    let idx = flip_offset_seed % packed.len();
    let mut tampered = packed;
    tampered[idx] ^= 1u8 << (flip_bit % 8);

    let arch_res = catch_unwind(AssertUnwindSafe(|| {
        PckArchive::from_bytes(tampered.clone(), 0)
    }));
    match arch_res {
        Err(_) => return Err("PckArchive::from_bytes panicked on bitflip".to_owned()),
        Ok(Err(_)) => {}
        Ok(Ok(arch)) => {
            if let Ok(read_back) = arch.read_file("res://data/payload.bin")
                && read_back != actual_payload.as_slice()
            {
                return Err(
                    "PckArchive silently returned corrupted payload after bitflip".to_owned(),
                );
            }
        }
    }

    let mut vfs = PackOverlayVfs::new();
    let vfs_res = catch_unwind(AssertUnwindSafe(|| {
        vfs.load_resource_pack_bytes("tampered.pck", tampered, true, 0)
    }));
    match vfs_res {
        Err(_) => return Err("PackOverlayVfs panicked on bitflip".to_owned()),
        Ok(Err(_)) => {}
        Ok(Ok(_)) => {
            let expected_sha = sha256_digest(&actual_payload);
            if let Ok(read_back) =
                vfs.read_file_verified_sha256("res://data/payload.bin", &expected_sha)
                && read_back != actual_payload
            {
                return Err("PackOverlayVfs silently returned corrupted payload".to_owned());
            }
        }
    }

    Ok(())
}

/// Fuzzes cyclic dependency graphs in both `DependencyDag` and live `ResourceLoader`:
/// every directed graph containing a cycle must be rejected cleanly with a closed cycle path.
pub fn check_cyclic_dependency_graph_rejection(
    node_count: usize,
    extra_edges: &[(usize, usize)],
) -> Result<(), String> {
    let n = node_count.clamp(2, 8);
    let mut dag = DependencyDag::new();
    let names: Vec<String> = (0..n).map(|i| format!("res://cyc/node_{i}.json")).collect();
    for name in &names {
        dag.add_node(name.clone());
    }
    // Guarantee at least one closed ring 0 -> 1 -> ... -> n-1 -> 0
    for i in 0..n {
        let next = (i + 1) % n;
        dag.add_edge(&names[i], &names[next]);
    }
    for &(u, v) in extra_edges {
        dag.add_edge(&names[u % n], &names[v % n]);
    }

    match dag.validate_acyclic() {
        Ok(()) => return Err("DependencyDag failed to reject guaranteed cycle".to_owned()),
        Err(cycle) => {
            if cycle.len() < 2 || cycle.first() != cycle.last() {
                return Err(format!("DependencyDag cycle path not closed: {cycle:?}"));
            }
        }
    }
    if dag.topological_sort().is_ok() {
        return Err("DependencyDag::topological_sort succeeded on cyclic graph".to_owned());
    }

    // Live ResourceLoader check using JsonManifestFormatLoader
    let (loader, mem) = ResourceLoader::new();
    loader.register_format_loader(Arc::new(JsonManifestFormatLoader));
    for i in 0..n {
        let next = (i + 1) % n;
        let json = format!("{{\"dependencies\":[\"{}\"]}}", names[next]);
        let _ = mem.insert(&names[i], json.into_bytes());
    }
    let res = loader.load_blocking(&names[0], LoadPriority::High);
    match res {
        Err(ResourceLoadError::DependencyCycle { cycle }) => {
            if cycle.len() < 2 || cycle.first() != cycle.last() {
                return Err(format!("ResourceLoader cycle not closed: {cycle:?}"));
            }
        }
        other => {
            return Err(format!(
                "ResourceLoader expected DependencyCycle, got {other:?}"
            ));
        }
    }
    Ok(())
}

/// Fuzzes `Tween` easing boundary/monotonicity invariants and `Curve3D` arc-length
/// monotonicity and `PathFollow3D` clamping invariants.
pub fn check_tween_and_curve3d_monotonicity(
    step_dts: &[f64],
    ctrl_points: &[[f32; 3]],
) -> Result<(), String> {
    // 1. Monotonic transition curves must be bounded and non-decreasing for EaseType::In and EaseType::Out
    let monotonic_transitions = [
        TransitionType::Linear,
        TransitionType::Sine,
        TransitionType::Quad,
        TransitionType::Cubic,
        TransitionType::Quart,
        TransitionType::Quint,
        TransitionType::Expo,
        TransitionType::Circ,
    ];
    for trans in monotonic_transitions {
        for ease in [EaseType::In, EaseType::Out, EaseType::InOut] {
            let y0 = evaluate_transition_ease(trans, ease, 0.0);
            let y1 = evaluate_transition_ease(trans, ease, 1.0);
            if y0 != 0.0 || y1 != 1.0 {
                return Err(format!("{trans:?}/{ease:?} violated [0,1] endpoints"));
            }
            let mut prev = y0;
            for step in 1..=20 {
                let u = step as f64 / 20.0;
                let y = evaluate_transition_ease(trans, ease, u);
                if !y.is_finite() || y + 1e-9 < prev {
                    return Err(format!(
                        "{trans:?}/{ease:?} violated monotonicity at u={u}: prev={prev}, y={y}"
                    ));
                }
                prev = y;
            }
        }
    }

    // Step a Tween over positive dts and verify total_elapsed_time is strictly non-decreasing
    let mut tw = Tween::new();
    tw.set_trans(TransitionType::Cubic).set_ease(EaseType::Out);
    tw.tween_property(1, "x", TweenValue::F64(10.0), 1.0)
        .with_from(TweenValue::F64(0.0));
    let mut prev_elapsed = 0.0;
    let mut prev_val = 0.0;
    for &dt in step_dts {
        let dt_pos = dt.abs().clamp(0.001, 0.25);
        let rep = tw.step(dt_pos);
        if tw.total_elapsed_time() < prev_elapsed {
            return Err("Tween elapsed time regressed".to_owned());
        }
        prev_elapsed = tw.total_elapsed_time();
        for ch in rep.property_changes {
            if let TweenValue::F64(val) = ch.value {
                if !val.is_finite() || val + 1e-6 < prev_val {
                    return Err(format!("Tween Cubic/Out regressed: {prev_val} -> {val}"));
                }
                prev_val = val;
            }
        }
    }

    // 2. Curve3D monotonicity and PathFollow3D sampling invariants
    let mut curve = Curve3D::new();
    if ctrl_points.len() < 2 {
        curve.add_point([0.0, 0.0, 0.0], [0.0; 3], [0.5, 0.0, 0.0], 0.0);
        curve.add_point([2.0, 1.0, 0.0], [-0.5, 0.0, 0.0], [0.0; 3], 0.0);
    } else {
        for p in ctrl_points.iter().take(8) {
            curve.add_point(
                [
                    p[0].clamp(-50.0, 50.0),
                    p[1].clamp(-50.0, 50.0),
                    p[2].clamp(-50.0, 50.0),
                ],
                [-0.2, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                0.0,
            );
        }
    }
    let total_len = curve.get_baked_length();
    if !total_len.is_finite() || total_len < 0.0 {
        return Err(format!(
            "Curve3D produced invalid baked length: {total_len}"
        ));
    }
    let mut follow = PathFollow3D {
        loop_enabled: false,
        ..Default::default()
    };
    let mut prev_ratio = -1.0_f32;
    for i in 0..=8 {
        let ratio = i as f32 / 8.0;
        follow.set_progress_ratio(ratio, &mut curve);
        let r = follow.progress_ratio(&mut curve);
        let sample = follow.evaluate(&mut curve);
        if !r.is_finite() || (total_len > 1e-4 && r + 1e-5 < prev_ratio) {
            return Err(format!(
                "PathFollow3D progress ratio non-monotonic: {prev_ratio} -> {r}"
            ));
        }
        prev_ratio = r;
        if !sample.position.iter().all(|c| c.is_finite())
            || !sample.forward.iter().all(|c| c.is_finite())
            || !sample.up.iter().all(|c| c.is_finite())
        {
            return Err("PathFollow3D evaluation produced non-finite frame".to_owned());
        }
    }
    // Verify loop_enabled = true wraps 1.0 back to 0.0 when total_len > 1e-6
    follow.loop_enabled = true;
    follow.set_progress_ratio(1.0, &mut curve);
    if total_len > 1e-6 && follow.progress_ratio(&mut curve).abs() > 1e-5 {
        return Err(format!(
            "PathFollow3D loop=true did not wrap 1.0 -> 0.0 (got {})",
            follow.progress_ratio(&mut curve)
        ));
    }

    Ok(())
}

// ============================================================================
// Receipt Aggregator for Wave 2 Proptest Corpus + All Pipelines
// ============================================================================

/// Runs deterministic corpus checks for all 7 Wave 2 adversarial fuzzers.
pub fn verify_godot_plus_wave2_proptest_corpus_suites() -> Vec<VerificationReceipt> {
    let mut receipts = Vec::new();

    // 1. Degenerate triangles
    let mut deg_cases = 0usize;
    let mut deg_ok = true;
    let deg_inputs: [&[[[f32; 3]; 3]]; 4] = [
        &[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        &[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]],
        &[[[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        &[[[1e7, 0.0, 0.0], [0.0, 1e7, 0.0], [0.0, 0.0, 1e7]]],
    ];
    for tris in deg_inputs {
        deg_cases += 1;
        if check_degenerate_triangles_resilience(tris).is_err() {
            deg_ok = false;
        }
    }
    receipts.push(VerificationReceipt {
        suite_name: "godot_plus_degenerate_triangles_corpus".to_owned(),
        cases_executed: deg_cases,
        invariants_held: deg_ok,
    });

    // 2. NaN/Inf velocities
    let mut nan_cases = 0usize;
    let mut nan_ok = true;
    for vel in [
        [f32::NAN, 0.0, 0.0],
        [f32::INFINITY, -f32::INFINITY, f32::NAN],
        [1e-40, -1e-40, 1e12],
    ] {
        for dt in [0.016, 0.0, -1.0, f32::NAN, f32::INFINITY] {
            nan_cases += 1;
            if check_nan_inf_velocities_resilience(vel, dt).is_err() {
                nan_ok = false;
            }
        }
    }
    receipts.push(VerificationReceipt {
        suite_name: "godot_plus_nan_inf_velocities_corpus".to_owned(),
        cases_executed: nan_cases,
        invariants_held: nan_ok,
    });

    // 3. Overlapping FogVolume + Decal stress
    let fog_stress = [
        (0, [0.0, 1.0, 0.0], [2.0, 2.0, 2.0], 1.2, 0.6),
        (1, [0.5, 1.2, 0.2], [1.5, 1.5, 1.5], -0.4, -0.2),
        (2, [-0.5, 0.8, 0.0], [2.0, 2.0, 2.0], 0.8, 0.85),
        (3, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0.2, 0.4),
    ];
    let dec_stress = [
        ([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [1.0, 0.2, 0.1, 0.8], 0.9),
        ([0.2, 0.0, 0.1], [1.5, 1.5, 1.5], [0.1, 0.8, 0.3, 0.6], 0.5),
    ];
    receipts.push(VerificationReceipt {
        suite_name: "godot_plus_overlapping_fog_decals_corpus".to_owned(),
        cases_executed: 1,
        invariants_held: check_overlapping_fog_and_decals_stress(&fog_stress, &dec_stress).is_ok(),
    });

    // 4. Random .gdshader fuzz corpus
    let mut sh_cases = 0usize;
    let mut sh_ok = true;
    for domain in 0..6 {
        for body in [
            "void fragment() { ALBEDO = vec3(1.0); }",
            "uniform float x : hint_range(0.0, 1.0);\n\0invalid",
            "#define A B\n#define B A\nvoid fragment() { float x = A; }",
            "{{{{}}}(())[;",
        ] {
            sh_cases += 1;
            if check_random_gdshader_fuzz(domain, body).is_err() {
                sh_ok = false;
            }
        }
    }
    receipts.push(VerificationReceipt {
        suite_name: "godot_plus_gdshader_fuzz_corpus".to_owned(),
        cases_executed: sh_cases,
        invariants_held: sh_ok,
    });

    // 5. .pck bit-flip tamper corpus
    let mut pck_cases = 0usize;
    let mut pck_ok = true;
    for v3 in [false, true] {
        for off in [0, 12, 48, 96, 150, 220] {
            for bit in 0..4 {
                pck_cases += 1;
                if check_pck_bitflip_tamper_fuzz(v3, b"godot_plus_pck_payload_data_1234", off, bit)
                    .is_err()
                {
                    pck_ok = false;
                }
            }
        }
    }
    receipts.push(VerificationReceipt {
        suite_name: "godot_plus_pck_bitflip_corpus".to_owned(),
        cases_executed: pck_cases,
        invariants_held: pck_ok,
    });

    // 6. Cyclic dependency graphs
    let mut cyc_cases = 0usize;
    let mut cyc_ok = true;
    for n in 2..=5 {
        cyc_cases += 1;
        if check_cyclic_dependency_graph_rejection(n, &[(0, 0), (1, 0)]).is_err() {
            cyc_ok = false;
        }
    }
    receipts.push(VerificationReceipt {
        suite_name: "godot_plus_cyclic_dependency_corpus".to_owned(),
        cases_executed: cyc_cases,
        invariants_held: cyc_ok,
    });

    // 7. Tween & Curve3D monotonicity
    receipts.push(VerificationReceipt {
        suite_name: "godot_plus_tween_curve3d_monotonicity_corpus".to_owned(),
        cases_executed: 1,
        invariants_held: check_tween_and_curve3d_monotonicity(
            &[0.05, 0.1, 0.15, 0.2, 0.25, 0.25],
            &[[0.0, 0.0, 0.0], [1.0, 2.0, 1.0], [3.0, 1.5, -1.0]],
        )
        .is_ok(),
    });

    receipts
}

/// Runs all Wave 2 cross-crate integration pipelines + adversarial corpus suites.
pub fn run_all_godot_plus_suites() -> Vec<VerificationReceipt> {
    let mut receipts = vec![
        verify_godot_plus_csg_nav_crowd_rapier_pipeline(),
        verify_godot_plus_noise_curve_lightmap_gdshader_hdr_pipeline(),
        verify_godot_plus_resource_dag_mod_vfs_pck_config_pipeline(),
        verify_godot_plus_multiplayer_audio_xr_pipeline(),
    ];
    receipts.extend(verify_godot_plus_wave2_proptest_corpus_suites());
    receipts
}
