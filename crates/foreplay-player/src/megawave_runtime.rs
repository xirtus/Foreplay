// SPDX-License-Identifier: MPL-2.0
//! Unified Megawave Player Causal Loop (`MPL-2.0`, zero `todo!()`).
//!
//! Couples on every frame/tick:
//! - [`WorldField`] + [`ResponsePalette`] (`foreplay-core::causal_field`) + [`PhysTalkCommand`] events
//!   (`Rain` / `Fire` / `TireRut` / `SnowCarve`)
//! - [`TesseraClusterPipeline`] (`DgfBlock128` + `ResidentClusterPool`) & [`TerrainClipmapMesh`] +
//!   [`SparseRegionGrid`] (`foreplay-terrain::clipmap`) synced with `hole` cave portals ([`GpuSparseSdfTree`])
//! - [`ContinuumWorld`] (`ContinuumStatelessPass` + `ContinuumMatterSolver` + `ContinuumDeformSolver`)
//!   synced with [`WorldField`] moisture / wind / snow load
//! - [`SurfaceResponse::evaluate_from_causal_cell`] + [`apply_contact_to_world_field_with_palette`]
//! - `foreplay-flora` ([`RelightableFloraSplat48`] + [`SoftwareOmm64`] + [`FloraCausalResponse`])
//! - Zero-WAV `foreplay-audio` ([`ModalAudioGraph`] + [`KlankCanopySynth`] + [`trace_canopy_rays_causal`])
//!   driven directly by the exact same [`WorldField`] + [`ResponsePalette`]
//! - `O(clusters)` [`ClusterProjectionDelta`] push-forward onto [`RelightableCausalSplat48`] (`KHR_spz`
//!   10-10-10-2 quaternions) ready for GPU zero-readback rendering in `FernbankCausalFieldPass`.

use bevy_math::{Mat3, Quat, Vec2, Vec3};
use foreplay_audio::klank_canopy::{
    AcousticCanopyProxy, CanopyAcousticFieldReport, CanopyCwbvh8, CanopyWindDrive,
    KLANK_SAMPLE_RATE_HZ, KlankCanopySynth, trace_canopy_rays_causal,
};
use foreplay_audio::modal_graph::{CausalModalSurfaceParams, ModalAudioGraph};
use foreplay_audio::spatial3d::AudioListener3D;
use foreplay_core::causal_field::{
    ActiveTier, CausalClusterBinding16, ClusterProjectionDelta, DIRTY_HYDRO, DIRTY_MECH,
    DIRTY_THERMO, FieldCellCoord, PhysTalkCommand, ResponseCardId, ResponseEnv, WorldField,
    WorldFieldCell32,
};
use foreplay_flora::{
    CausalEnvSample, FloraCausalResponse, FloraDynamicState, RelightableFloraSplat48,
    SoftwareOmm64, bake_leaf_shape_omm, bake_tree_canopy_splats, grow, species,
};
use foreplay_gameplay::surface::{
    CausalSurfaceEvaluation, ContactFeedback, ContactPatch, SurfaceResponse,
    apply_contact_to_world_field_with_palette, surface_cell_coord,
};
use foreplay_render::continuum::{
    ContinuumClothModulation, ContinuumWorld, ContinuumWorldFieldSample, ContinuumWorldReceipt,
    GpuContinuumParticle, ViscosityPreset,
};
use foreplay_render::gaussian_causal_splats::{
    CausalMaterialKind, RelightableCausalSplat48, SplatRelightUniforms,
};
use foreplay_render::gpu_foliage_cull::GpuFoliageInstance;
use foreplay_render::gpu_grass_compute::GpuGrassUniforms;
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
use foreplay_render::nanite_cluster_codec::{ClusterEncodeOptions, ClusterVertexProfile};
use foreplay_render::nanite_virtual_stream::{
    GpuVirtualCluster, NO_PARENT_CLUSTER, NaniteStreamUniforms, VramPoolBudget,
};
use foreplay_render::nanite_vsm_sparse_sdf::{
    GpuSparseSdfCarveUniforms, GpuSparseSdfTree, GpuVsmDirtyCullUniforms, SparseSdfCarveKind,
    carve_sparse_sdf_cpu,
};
use foreplay_render::pipeline::Frustum;
use foreplay_render::tessera::{
    DGF128_DEFAULT_GRID_EXP, TesseraClusterPipeline, TesseraFramePlan, VeloClusterInstance,
};
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};
use foreplay_terrain::clipmap::{SparseRegionGrid, TerrainClipmapMesh};
use foreplay_terrain::field::HeightField;

/// Default audio block length (samples per tick @ 48 kHz ≈ 5.33 ms).
pub const MEGAWAVE_AUDIO_BLOCK_FRAMES: usize = 256;

/// Causal intervention events dispatched into [`MegawaveWorldRuntime`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MegawaveCausalEvent {
    /// Injects rain moisture + water film into `WorldField` and spawns Tier-0 Continuum mist.
    Rain {
        center: Vec3,
        radius_m: f32,
        intensity: f32,
    },
    /// Ignites combustible cells in `WorldField` and injects thermal / ember energy.
    Fire {
        center: Vec3,
        radius_m: f32,
        temperature_c: f32,
        fuel_boost: f32,
    },
    /// Applies a vehicle/avatar tire contact patch, carving ruts, compacting soil, and heating frost.
    TireRut {
        center: Vec3,
        velocity: Vec3,
        load_n: f32,
        area_m2: f32,
    },
    /// Carves a snow/slush trench and updates Continuum snow droop + looseness.
    SnowCarve {
        start: Vec3,
        end: Vec3,
        half_width_m: f32,
        depth_m: f32,
        looseness_boost: f32,
    },
    /// Direct [`PhysTalkCommand`] intervention on [`WorldField`].
    RawPhysTalk(PhysTalkCommand),
}

/// Summary receipt returned by [`MegawaveWorldRuntime::step`].
#[derive(Clone, Debug)]
pub struct MegawaveTickReceipt {
    pub tick: u64,
    pub world_field_digest: u64,
    pub populated_cells: usize,
    pub continuum: ContinuumWorldReceipt,
    pub continuum_field_sample: ContinuumWorldFieldSample,
    pub cloth_modulation: ContinuumClothModulation,
    pub surface_evals: Vec<CausalSurfaceEvaluation>,
    pub contact_feedbacks: Vec<ContactFeedback>,
    pub tessera_dgf_blocks: usize,
    pub tessera_bytes_per_tri: f64,
    pub tessera_visible_foliage: usize,
    pub active_cave_portals: usize,
    pub flora_cluster_count: usize,
    pub relightable_splat_count: usize,
    pub modal_audio_params: Option<CausalModalSurfaceParams>,
    pub canopy_report: CanopyAcousticFieldReport,
    pub modal_audio_rms: f32,
    pub canopy_audio_rms: f32,
}

/// Unified player runtime orchestrating `WorldField`, `Continuum`, `Tessera`, `TerrainClipmap`,
/// `SurfaceResponse`, `Flora`, `RelightableCausalSplat48` cluster deltas, and Zero-WAV audio.
pub struct MegawaveWorldRuntime {
    pub continuum: ContinuumWorld,
    pub tessera: TesseraClusterPipeline,
    pub clipmap_mesh: TerrainClipmapMesh,
    pub terrain_grid: SparseRegionGrid,
    pub terrain_clusters: Vec<GpuVirtualCluster>,
    pub cluster_cell_coords: Vec<FieldCellCoord>,
    pub cluster_bindings: Vec<CausalClusterBinding16>,
    pub cluster_deltas: Vec<ClusterProjectionDelta>,
    pub relight_splats: Vec<RelightableCausalSplat48>,
    pub flora_anchor_coords: Vec<FieldCellCoord>,
    pub flora_evergreen: Vec<bool>,
    pub flora_base_splats: Vec<RelightableFloraSplat48>,
    pub flora_live_splats: Vec<RelightableFloraSplat48>,
    pub flora_omm_masks: Vec<SoftwareOmm64>,
    pub flora_dynamic_states: Vec<FloraDynamicState>,
    pub flora_responses: Vec<FloraCausalResponse>,
    pub modal_graph: ModalAudioGraph,
    pub canopy_bvh: CanopyCwbvh8,
    pub canopy_synth: KlankCanopySynth,
    pub last_canopy_report: CanopyAcousticFieldReport,
    pub last_modal_audio_block: Vec<[f32; 2]>,
    pub last_canopy_audio_block: Vec<[f32; 2]>,
    pub last_tessera_plan: Option<TesseraFramePlan>,
    pub pending_events: Vec<MegawaveCausalEvent>,
    pub cave_portal_count: usize,
    pub tick: u64,
    pub time_sec: f32,
    pub wind_velocity: Vec3,
    modal_scratch_l: Vec<f32>,
    modal_scratch_r: Vec<f32>,
}

impl std::fmt::Debug for MegawaveWorldRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MegawaveWorldRuntime")
            .field("tick", &self.tick)
            .field("time_sec", &self.time_sec)
            .field(
                "populated_cells",
                &self.continuum.world_field.populated_cell_count(),
            )
            .field("cluster_deltas", &self.cluster_deltas.len())
            .field("relight_splats", &self.relight_splats.len())
            .field("flora_live_splats", &self.flora_live_splats.len())
            .field("dgf_blocks", &self.tessera.dgf_pool.blocks.len())
            .field("cave_portal_count", &self.cave_portal_count)
            .finish()
    }
}

impl MegawaveWorldRuntime {
    /// Initializes a complete Megawave runtime world centered around `origin`.
    pub fn new(
        device_wrap: Option<&WgpuRenderDevice>,
        seed: u64,
        origin: Vec3,
    ) -> Result<Self, String> {
        let mut continuum = ContinuumWorld::new(device_wrap, ViscosityPreset::Water)
            .map_err(|e| format!("continuum init failed: {e}"))?;
        continuum.world_field = WorldField::new(1.0);
        continuum.env = ResponseEnv {
            ambient_temp_c: 14.0,
            wind_speed_mps: 5.2,
            precip_rate: 0.0,
            ..ResponseEnv::default()
        };

        // Seed a representative patch of causal cells around `origin` (forest floor, loam, snow ridge, timber).
        let center_cell = continuum.world_field.world_to_cell(origin);
        let mut cluster_cell_coords = Vec::new();
        for dz in -4_i32..=4 {
            for dx in -4_i32..=4 {
                let coord = FieldCellCoord {
                    x: center_cell.x + dx,
                    y: center_cell.y,
                    z: center_cell.z + dz,
                };
                let (card, temp_c) = if dz < -1 {
                    (ResponseCardId::PowderSnow, -4.0)
                } else if dx > 1 {
                    (ResponseCardId::DryPineNeedles, 20.0)
                } else if dx < -1 {
                    (ResponseCardId::MuddyLoam, 16.0)
                } else {
                    (ResponseCardId::Granite, 15.0)
                };
                let mut cell = WorldFieldCell32::with_card(card, temp_c);
                cell.set_active_tier(ActiveTier::Hz30);
                continuum.world_field.set_cell(coord, cell);
                cluster_cell_coords.push(coord);
            }
        }

        // Build Tessera virtual geometry pipeline + DGF-128 block + SparseRegionGrid + Clipmap + Sparse SDF.
        let caps = device_wrap
            .map(|d| d.hardware_capabilities().clone())
            .unwrap_or_default();
        let mut tessera = TesseraClusterPipeline::new(&caps, VramPoolBudget::default());

        let region_res = 32_u32;
        let texel_size_m = 1.0_f32;
        let mut terrain_grid = SparseRegionGrid::new(region_res, texel_size_m)
            .map_err(|e| format!("SparseRegionGrid init failed: {e}"))?;
        let base_region = terrain_grid.world_to_region_coord(Vec2::new(origin.x, origin.z));
        for rz in (base_region[1] - 1)..=(base_region[1] + 1) {
            for rx in (base_region[0] - 1)..=(base_region[0] + 1) {
                let r_origin = terrain_grid.region_world_origin([rx, rz]);
                let mut hf = HeightField::new(region_res, region_res, r_origin, texel_size_m)
                    .map_err(|e| format!("HeightField init failed: {e}"))?;
                for z in 0..region_res {
                    for x in 0..region_res {
                        let wx = r_origin.x + x as f32 * texel_size_m;
                        let wz = r_origin.y + z as f32 * texel_size_m;
                        let h = origin.y + 0.35 * (wx * 0.08).sin() + 0.25 * (wz * 0.09).cos();
                        hf.data[(z * region_res + x) as usize] = h;
                    }
                }
                terrain_grid
                    .insert_region_from_heightfield([rx, rz], &hf, None)
                    .map_err(|e| format!("insert terrain region failed: {e}"))?;
            }
        }

        let clipmap_mesh = TerrainClipmapMesh::build(4, 16, 1.0, 2.0)
            .map_err(|e| format!("TerrainClipmapMesh build failed: {e}"))?;

        let mut sdf_tree = GpuSparseSdfTree::new(
            [origin.x - 16.0, origin.y - 8.0, origin.z - 16.0],
            [4, 2, 4],
            1.0,
            4.0,
        );
        sdf_tree.populate_from_analytical_sdf(|p| {
            let h = origin.y + 0.35 * (p.x * 0.08).sin() + 0.25 * (p.z * 0.09).cos();
            p.y - h
        });
        tessera.sparse_sdf = Some(sdf_tree);

        // Bake a 6x6 terrain patch cluster into Tessera's DgfBlockPool + PackedClusterPool
        // using a boustrophedon strip and `grid_exponent = -4` (6.25 cm grid step).
        let mut verts = Vec::with_capacity(36);
        for z in 0..6_usize {
            for x in 0..6_usize {
                let px = origin.x + (x as f32) * 0.25 - 0.625;
                let pz = origin.z + (z as f32) * 0.25 - 0.625;
                let py = origin.y + ((x ^ z) & 1) as f32 * 0.0625;
                verts.push(GpuVisBufVertex::new(
                    [px, py, pz],
                    [0.0, 1.0, 0.0],
                    [x as f32 / 5.0, z as f32 / 5.0],
                ));
            }
        }
        let mut tris = Vec::with_capacity(50);
        for r in 0..5_u8 {
            if r % 2 == 0 {
                for c in 0..5_u8 {
                    let tl = r * 6 + c;
                    let tr = tl + 1;
                    let bl = (r + 1) * 6 + c;
                    let br = bl + 1;
                    if r > 0 && c == 0 {
                        tris.push([tr, tl, bl]);
                        tris.push([tr, bl, br]);
                    } else {
                        tris.push([tl, bl, tr]);
                        tris.push([tr, bl, br]);
                    }
                }
            } else {
                for c in (0..5_u8).rev() {
                    let tl = r * 6 + c;
                    let tr = tl + 1;
                    let bl = (r + 1) * 6 + c;
                    let br = bl + 1;
                    if c == 4 {
                        tris.push([tr, tl, br]);
                        tris.push([br, tl, bl]);
                    } else {
                        tris.push([br, tr, tl]);
                        tris.push([br, tl, bl]);
                    }
                }
            }
        }
        let flora_spruce_omm =
            bake_leaf_shape_omm(species::SPRUCE.leaf, species::SPRUCE.leaf_aspect).omm2[0];
        let tessera_omm =
            foreplay_render::arbor_nanite_gpu::SoftwareOmm64::from_u64(flora_spruce_omm.to_u64());
        let _ = tessera
            .register_cluster(
                &verts,
                &tris,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
                (DGF128_DEFAULT_GRID_EXP + 6).min(-4),
                Some(tessera_omm),
            )
            .map_err(|e| format!("Tessera register_cluster failed: {e}"))?;

        let terrain_clusters = vec![GpuVirtualCluster::new(
            [origin.x, origin.y, origin.z, 12.0],
            [origin.x, origin.y, origin.z, 16.0],
            0.0,
            100.0,
            0,
            0,
            tris.len() as u32,
            0,
            0,
            0,
        )];

        // Build O(clusters) bindings + ClusterProjectionDeltas + RelightableCausalSplat48 surface splats.
        let mut cluster_bindings = Vec::with_capacity(cluster_cell_coords.len());
        let mut cluster_deltas = Vec::with_capacity(cluster_cell_coords.len());
        let mut relight_splats = Vec::with_capacity(cluster_cell_coords.len() * 4);
        for (cell_idx, &coord) in cluster_cell_coords.iter().enumerate() {
            let cell = continuum
                .world_field
                .get_cell(coord)
                .copied()
                .unwrap_or_default();
            let card_id = cell.response_palette_id();
            let center = continuum.world_field.cell_center(coord);
            cluster_deltas.push(ClusterProjectionDelta::from_deformation_gradient(
                Mat3::IDENTITY,
                1.35,
                &cell,
            ));
            let albedo = match ResponseCardId::from_u16(card_id) {
                Some(ResponseCardId::PowderSnow) => [0.90, 0.93, 0.98],
                Some(ResponseCardId::DryPineNeedles) => [0.36, 0.25, 0.11],
                Some(ResponseCardId::MuddyLoam) => [0.24, 0.18, 0.12],
                _ => [0.42, 0.41, 0.39],
            };
            let mat_kind = match ResponseCardId::from_u16(card_id) {
                Some(ResponseCardId::PowderSnow | ResponseCardId::WetSlush) => {
                    CausalMaterialKind::Snow
                }
                Some(ResponseCardId::DryPineNeedles | ResponseCardId::DryTimber) => {
                    CausalMaterialKind::Foliage
                }
                _ => CausalMaterialKind::Debris,
            };
            for sub in 0..4_u32 {
                let b_idx = cluster_bindings.len() as u32;
                let off = Vec3::new(
                    if sub & 1 == 0 { -0.25 } else { 0.25 },
                    0.05,
                    if sub & 2 == 0 { -0.25 } else { 0.25 },
                );
                cluster_bindings.push(CausalClusterBinding16::new(
                    cell_idx as u32,
                    card_id,
                    cell.semantic_dict_id(),
                    1.0,
                    0.85,
                    off,
                    0,
                ));
                let yaw = (sub as f32) * std::f32::consts::FRAC_PI_2;
                relight_splats.push(RelightableCausalSplat48::new(
                    Vec3::new(center.x + off.x, origin.y + 0.08, center.z + off.z),
                    Quat::from_rotation_y(yaw),
                    Vec3::new(0.24, 0.08, 0.24),
                    0.88,
                    albedo,
                    Vec3::Y,
                    0.75,
                    0.0,
                    cell.moisture() * 0.5,
                    0.0,
                    b_idx,
                    [0.0, 0.0, 0.0],
                    0,
                    0,
                    mat_kind,
                ));
            }
        }

        // Bake Flora species canopy splats + SoftwareOmm64 + FloraDynamicState.
        let spruce_model = grow::grow(&species::SPRUCE, seed ^ 0x5170_C001);
        let birch_model = grow::grow(&species::BIRCH, seed ^ 0xB18C_0002);
        let spruce_splats = bake_tree_canopy_splats(&spruce_model, &species::SPRUCE, 0, 12);
        let birch_splats = bake_tree_canopy_splats(&birch_model, &species::BIRCH, 1, 12);
        let birch_omm =
            bake_leaf_shape_omm(species::BIRCH.leaf, species::BIRCH.leaf_aspect).omm2[0];

        let mut flora_base_splats = Vec::new();
        let mut flora_anchor_coords = Vec::new();
        let mut flora_evergreen = Vec::new();
        let mut flora_omm_masks = Vec::new();
        let mut flora_dynamic_states = Vec::new();
        let flora_env = foreplay_flora::env::Env::default();

        let spruce_anchor = continuum
            .world_field
            .world_to_cell(origin + Vec3::new(2.0, 0.0, 2.0));
        let birch_anchor = continuum
            .world_field
            .world_to_cell(origin + Vec3::new(-2.0, 0.0, 2.0));
        for mut s in spruce_splats {
            let p = s.position() + origin + Vec3::new(2.0, 0.0, 2.0);
            s.pos = p.to_array();
            flora_base_splats.push(s);
            flora_anchor_coords.push(spruce_anchor);
            flora_evergreen.push(true);
            flora_omm_masks.push(flora_spruce_omm);
            flora_dynamic_states.push(FloraDynamicState::from_species_and_env(
                &species::SPRUCE,
                &flora_env,
                seed,
            ));
        }
        for mut s in birch_splats {
            let p = s.position() + origin + Vec3::new(-2.0, 0.0, 2.0);
            s.pos = p.to_array();
            flora_base_splats.push(s);
            flora_anchor_coords.push(birch_anchor);
            flora_evergreen.push(false);
            flora_omm_masks.push(birch_omm);
            flora_dynamic_states.push(FloraDynamicState::from_species_and_env(
                &species::BIRCH,
                &flora_env,
                seed ^ 7,
            ));
        }
        let flora_live_splats = flora_base_splats.clone();
        let flora_responses = vec![FloraCausalResponse::default(); flora_base_splats.len()];

        // Zero-WAV ModalAudioGraph + KlankCanopySynth + CanopyCwbvh8.
        let mut modal_graph = ModalAudioGraph::default_collision_graph(
            KLANK_SAMPLE_RATE_HZ,
            MEGAWAVE_AUDIO_BLOCK_FRAMES,
        )
        .map_err(|e| format!("ModalAudioGraph init failed: {e}"))?;
        modal_graph.set_listener(AudioListener3D {
            position: Vec3::new(origin.x, origin.y + 1.6, origin.z),
            velocity: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        });

        let canopy_proxies = vec![
            AcousticCanopyProxy::leaf_canopy(
                1,
                origin + Vec3::new(2.0, 4.5, 2.0),
                Vec3::splat(3.4),
                0.78,
                0.15,
            ),
            AcousticCanopyProxy::leaf_canopy(
                2,
                origin + Vec3::new(-2.0, 4.0, 2.0),
                Vec3::splat(3.2),
                0.72,
                0.15,
            ),
            AcousticCanopyProxy::bark_segment(
                3,
                origin + Vec3::new(2.0, 0.0, 2.0),
                origin + Vec3::new(2.0, 5.0, 2.0),
                0.28,
            ),
            AcousticCanopyProxy::wet_cliff(
                4,
                origin + Vec3::new(-12.0, 0.0, -16.0),
                origin + Vec3::new(12.0, 8.0, -12.0),
                0.85,
                0.72,
            ),
        ];
        let canopy_bvh = CanopyCwbvh8::build(&canopy_proxies);
        let canopy_synth = KlankCanopySynth::new(KLANK_SAMPLE_RATE_HZ, seed ^ 0xCA40_1234);

        Ok(Self {
            continuum,
            tessera,
            clipmap_mesh,
            terrain_grid,
            terrain_clusters,
            cluster_cell_coords,
            cluster_bindings,
            cluster_deltas,
            relight_splats,
            flora_anchor_coords,
            flora_evergreen,
            flora_base_splats,
            flora_live_splats,
            flora_omm_masks,
            flora_dynamic_states,
            flora_responses,
            modal_graph,
            canopy_bvh,
            canopy_synth,
            last_canopy_report: CanopyAcousticFieldReport::default(),
            last_modal_audio_block: vec![[0.0, 0.0]; MEGAWAVE_AUDIO_BLOCK_FRAMES],
            last_canopy_audio_block: vec![[0.0, 0.0]; MEGAWAVE_AUDIO_BLOCK_FRAMES],
            last_tessera_plan: None,
            pending_events: Vec::new(),
            cave_portal_count: 0,
            tick: 0,
            time_sec: 0.0,
            wind_velocity: Vec3::new(4.2, 0.2, 1.5),
            modal_scratch_l: vec![0.0; MEGAWAVE_AUDIO_BLOCK_FRAMES],
            modal_scratch_r: vec![0.0; MEGAWAVE_AUDIO_BLOCK_FRAMES],
        })
    }

    /// Enqueues a causal event to be applied on the next [`Self::step`].
    pub fn enqueue_event(&mut self, event: MegawaveCausalEvent) {
        self.pending_events.push(event);
    }

    /// Carves a volumetric cave portal in `GpuSparseSdfTree` and synchronizes
    /// `SparseRegionGrid` terrain holes so physics & rendering match.
    pub fn carve_cave_portal(&mut self, center: Vec3, radius_m: f32) -> usize {
        let Some(sdf_tree) = self.tessera.sparse_sdf.as_mut() else {
            return 0;
        };
        let uniforms = GpuSparseSdfCarveUniforms::sphere(
            sdf_tree,
            SparseSdfCarveKind::SubtractSphere,
            center.to_array(),
            radius_m.max(0.5),
        );
        let _ = carve_sparse_sdf_cpu(sdf_tree, &uniforms);
        let carved = self
            .terrain_grid
            .carve_cave_portal_from_sdf_tree(sdf_tree, 0.75);
        self.cave_portal_count += usize::from(carved > 0);
        carved
    }

    /// Ensures causal cells exist in a horizontal disc around `center` so interventions never drop.
    fn ensure_cells_in_radius(
        &mut self,
        center: Vec3,
        radius_m: f32,
        default_card: ResponseCardId,
        default_temp_c: f32,
    ) {
        let r = radius_m.clamp(0.5, 16.0).ceil() as i32;
        let base = self.continuum.world_field.world_to_cell(center);
        for dz in -r..=r {
            for dx in -r..=r {
                if (dx * dx + dz * dz) as f32 > (radius_m + 1.0) * (radius_m + 1.0) {
                    continue;
                }
                let c = FieldCellCoord {
                    x: base.x + dx,
                    y: base.y,
                    z: base.z + dz,
                };
                if self.continuum.world_field.get_cell(c).is_none() {
                    let mut cell = WorldFieldCell32::with_card(default_card, default_temp_c);
                    cell.set_active_tier(ActiveTier::Hz30);
                    self.continuum.world_field.set_cell(c, cell);
                }
            }
        }
    }

    fn apply_single_event(
        &mut self,
        event: MegawaveCausalEvent,
        dt: f32,
        surface_evals: &mut Vec<CausalSurfaceEvaluation>,
        contact_feedbacks: &mut Vec<ContactFeedback>,
        latest_modal_params: &mut Option<CausalModalSurfaceParams>,
    ) {
        match event {
            MegawaveCausalEvent::Rain {
                center,
                radius_m,
                intensity,
            } => {
                let r = radius_m.max(0.5);
                let inten = intensity.clamp(0.05, 1.0);
                self.ensure_cells_in_radius(center, r, ResponseCardId::MuddyLoam, 14.0);
                self.continuum
                    .world_field
                    .apply_command(&PhysTalkCommand::InjectMoisture {
                        center,
                        radius_m: r,
                        delta_moisture: 0.45 * inten,
                        delta_water_depth_m: 0.045 * inten,
                    });
                self.continuum.env.precip_rate = self.continuum.env.precip_rate.max(inten);
                let rain_particle = GpuContinuumParticle::new(
                    (center + Vec3::new(0.0, 2.5, 0.0)).to_array(),
                    (self.wind_velocity * 0.4 + Vec3::new(0.0, -6.5, 0.0)).to_array(),
                    1.2,
                    [0.53, 0.80, 0.93],
                    0.06,
                );
                self.continuum.tier0.vfx_world.particles.push(rain_particle);
            }
            MegawaveCausalEvent::Fire {
                center,
                radius_m,
                temperature_c,
                fuel_boost,
            } => {
                let r = radius_m.max(0.5);
                self.ensure_cells_in_radius(center, r, ResponseCardId::DryPineNeedles, 24.0);
                self.continuum
                    .world_field
                    .apply_command(&PhysTalkCommand::IgniteStimulus {
                        center,
                        radius_m: r,
                        temperature_c: temperature_c.clamp(220.0, 1400.0),
                        fuel_boost: fuel_boost.clamp(0.0, 1.0),
                    });
                self.continuum
                    .world_field
                    .apply_command(&PhysTalkCommand::InjectHeat {
                        center,
                        radius_m: r,
                        delta_temp_c: (temperature_c - 20.0).max(120.0),
                        max_temp_c: 1400.0,
                    });
                let ember_particle = GpuContinuumParticle::new(
                    (center + Vec3::new(0.0, 0.4, 0.0)).to_array(),
                    (self.wind_velocity * 0.5 + Vec3::new(0.0, 4.5, 0.0)).to_array(),
                    1.4,
                    [2.4, 0.85, 0.15],
                    0.09,
                );
                self.continuum
                    .tier0
                    .vfx_world
                    .particles
                    .push(ember_particle);
            }
            MegawaveCausalEvent::TireRut {
                center,
                velocity,
                load_n,
                area_m2,
            } => {
                let mut patch = ContactPatch::tire(center, load_n.max(100.0), area_m2.max(0.01));
                patch.velocity = velocity;
                self.ensure_cells_in_radius(center, 1.5, ResponseCardId::MuddyLoam, 16.0);
                let coord = surface_cell_coord(&self.continuum.world_field, center);
                if let Some(cell) = self.continuum.world_field.get_cell(coord).copied() {
                    let eval = SurfaceResponse::evaluate_from_causal_cell_with_env(
                        &cell,
                        &self.continuum.palette,
                        &patch,
                        &self.continuum.env,
                    );
                    surface_evals.push(eval);
                }
                let fb = apply_contact_to_world_field_with_palette(
                    &mut self.continuum.world_field,
                    coord,
                    &patch,
                    &self.continuum.palette,
                    dt,
                );
                contact_feedbacks.push(fb);
                let speed = velocity.length();
                if speed > 0.25 {
                    self.continuum
                        .world_field
                        .apply_command(&PhysTalkCommand::ApplyImpulse {
                            center,
                            radius_m: 1.25,
                            impulse_dir: velocity.normalize_or(Vec3::Z),
                            magnitude: (speed * 0.25).clamp(0.1, 10.0),
                            rut_depth_m: 0.035,
                        });
                }
                if let Some(updated_cell) = self.continuum.world_field.get_cell(coord) {
                    let params = self.modal_graph.dispatch_causal_contact_from_palette(
                        updated_cell,
                        &self.continuum.palette,
                        &self.continuum.env,
                        (load_n * 0.004).clamp(1.0, 24.0),
                        speed,
                        center.to_array(),
                        0.08,
                    );
                    *latest_modal_params = Some(params);
                }
            }
            MegawaveCausalEvent::SnowCarve {
                start,
                end,
                half_width_m,
                depth_m,
                looseness_boost,
            } => {
                let mid = (start + end) * 0.5;
                let span = (start.distance(end) * 0.5 + half_width_m).max(1.5);
                self.ensure_cells_in_radius(mid, span, ResponseCardId::PowderSnow, -4.0);
                self.continuum
                    .world_field
                    .apply_command(&PhysTalkCommand::CarveTrench {
                        start,
                        end,
                        half_width_m: half_width_m.max(0.25),
                        depth_m: depth_m.max(0.02),
                        looseness_boost: looseness_boost.clamp(0.0, 1.0),
                    });
            }
            MegawaveCausalEvent::RawPhysTalk(cmd) => {
                self.continuum.world_field.apply_command(&cmd);
            }
        }
    }

    /// Advances the unified Megawave world loop by one simulation tick (`dt` seconds).
    pub fn step(
        &mut self,
        device_wrap: Option<&WgpuRenderDevice>,
        dt: f32,
        contact_patches: &[ContactPatch],
        camera: &PerspectiveCamera3D,
    ) -> Result<MegawaveTickReceipt, String> {
        let clamped_dt = dt.clamp(1.0 / 240.0, 0.1);
        self.tick = self.tick.wrapping_add(1);
        self.time_sec += clamped_dt;

        let mut surface_evals = Vec::with_capacity(contact_patches.len() + 2);
        let mut contact_feedbacks = Vec::with_capacity(contact_patches.len() + 2);
        let mut latest_modal_params: Option<CausalModalSurfaceParams> = None;

        // 1. Drain queued PhysTalk / Megawave causal events.
        let events = std::mem::take(&mut self.pending_events);
        for ev in events {
            self.apply_single_event(
                ev,
                clamped_dt,
                &mut surface_evals,
                &mut contact_feedbacks,
                &mut latest_modal_params,
            );
        }

        // 2. Evaluate SurfaceResponse & apply contact patch feedback onto WorldField + ModalAudioGraph.
        for patch in contact_patches {
            let coord = surface_cell_coord(&self.continuum.world_field, patch.center);
            if let Some(cell) = self.continuum.world_field.get_cell(coord).copied() {
                let eval = SurfaceResponse::evaluate_from_causal_cell_with_env(
                    &cell,
                    &self.continuum.palette,
                    patch,
                    &self.continuum.env,
                );
                let speed = patch.velocity.length();
                let params = self.modal_graph.dispatch_causal_contact_from_palette(
                    &cell,
                    &self.continuum.palette,
                    &self.continuum.env,
                    (patch.load_n * 0.0025).clamp(0.0, 18.0),
                    speed,
                    patch.center.to_array(),
                    0.05,
                );
                latest_modal_params = Some(params);
                surface_evals.push(eval);
            }
            let fb = apply_contact_to_world_field_with_palette(
                &mut self.continuum.world_field,
                coord,
                patch,
                &self.continuum.palette,
                clamped_dt,
            );
            contact_feedbacks.push(fb);
        }

        // 3. Step Continuum (WorldField + Tier 0 + Tier 1 + Tier 2 cloth modulation).
        self.continuum.tier0.vfx_world.wind_cascade.ambient_wind = self.wind_velocity.to_array();
        let continuum_receipt = self
            .continuum
            .step(device_wrap, clamped_dt, camera.position.to_array())
            .map_err(|e| format!("ContinuumWorld::step failed: {e}"))?;

        // 4. Refresh O(clusters) ClusterProjectionDelta push-forward from WorldField cells.
        for (i, coord) in self.cluster_cell_coords.iter().enumerate() {
            let cell = self
                .continuum
                .world_field
                .get_cell(*coord)
                .copied()
                .unwrap_or_default();
            let rut = cell.rut_depth_m();
            let comp = cell.compaction();
            let squash_y = (1.0 - rut * 1.4 - (1.0 - comp) * 0.08).clamp(0.55, 1.15);
            let shear_x = (self.wind_velocity.x * 0.015).clamp(-0.25, 0.25);
            let f_mat = Mat3::from_cols(
                Vec3::new(1.0 + rut * 0.4, 0.0, 0.0),
                Vec3::new(shear_x, squash_y, 0.0),
                Vec3::new(0.0, 0.0, 1.0 + rut * 0.4),
            );
            self.cluster_deltas[i] =
                ClusterProjectionDelta::from_deformation_gradient(f_mat, 1.35, &cell);
            let u = cell.unpack_all();
            if u.rut_depth_m > 0.0 || u.temperature_c > 80.0 || u.moisture > 0.5 {
                let mut touched = cell;
                touched.set_dirty_bits(u.dirty_bits | DIRTY_MECH | DIRTY_THERMO | DIRTY_HYDRO);
                let _ = touched;
            }
        }

        // 5. Evaluate FloraCausalResponse -> RelightableFloraSplat48 + FloraDynamicState.
        let wind_speed = self.wind_velocity.length();
        for i in 0..self.flora_base_splats.len() {
            let cell = self
                .continuum
                .world_field
                .get_cell(self.flora_anchor_coords[i])
                .copied()
                .unwrap_or_default();
            let eval = self
                .continuum
                .palette
                .get(cell.response_palette_id())
                .evaluate(&cell, &self.continuum.env);
            let u = cell.unpack_all();
            let snow_load = if u.temperature_c <= 1.5 && u.moisture > 0.25 {
                (u.moisture * (1.0 - u.liquid_fraction)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let burn_sev = ((u.temperature_c - 220.0) / 500.0).clamp(0.0, 1.0);
            let sample = CausalEnvSample {
                moisture: u.moisture,
                temperature_c: u.temperature_c,
                burn_severity: burn_sev,
                char_severity: u.carbonization,
                snow_load,
                wetness: eval.wetness,
                wind_speed_mps: wind_speed,
                dt_sec: clamped_dt,
            };
            let resp = FloraCausalResponse::from_causal_sample(&sample, self.flora_evergreen[i]);
            self.flora_responses[i] = resp;
            self.flora_live_splats[i] = resp.apply_to_splat(&self.flora_base_splats[i]);
            let mut dyn_st = self.flora_dynamic_states[i];
            dyn_st.advance(clamped_dt, wind_speed, snow_load);
            self.flora_dynamic_states[i] = resp.apply_to_dynamic_state(&dyn_st);
        }

        // 6. Execute Tessera Virtual Geometry + Foliage/Grass WorkGraph + Dielectric frame plan.
        let vp = camera.view_projection_matrix();
        let proj = camera.projection_matrix();
        let frustum = Frustum::from_view_projection(&vp);
        let stream_u = NaniteStreamUniforms::new(
            &frustum,
            vp,
            proj,
            camera.position,
            camera.near,
            1280,
            720,
            1.0,
            1,
            1,
            0,
            None,
        );
        let vsm_u = GpuVsmDirtyCullUniforms::default();
        let grass_u = GpuGrassUniforms::from_frustum(
            &frustum,
            camera.position,
            32.0,
            0.5,
            8,
            64,
            0,
            0.5,
            clamped_dt,
            Vec2::new(self.wind_velocity.x, self.wind_velocity.z).normalize_or(Vec2::X),
        );
        let foliage_instances: Vec<GpuFoliageInstance> = self
            .flora_anchor_coords
            .iter()
            .take(4)
            .enumerate()
            .map(|(idx, c)| {
                let p = self.continuum.world_field.cell_center(*c);
                GpuFoliageInstance::new([p.x, p.y, p.z], 1.0, 2.2, idx as f32 * 0.5, 0)
            })
            .collect();
        let velo_instances = [VeloClusterInstance {
            id: 1,
            bounds_center: camera.position + Vec3::new(0.0, 0.0, -8.0),
            bounds_radius: 2.0,
            full_triangle_count: 1000,
            full_meshlet_count: 8,
            live_mutable_generation: 0,
            is_destructible: true,
        }];
        let plan = self.tessera.execute_frame_plan(
            &mut self.terrain_clusters,
            &[NO_PARENT_CLUSTER],
            &[vec![0]],
            &stream_u,
            None,
            None,
            &vsm_u,
            &[0],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &velo_instances,
            &foliage_instances,
            &grass_u,
            &frustum,
            camera.position,
            camera.fov_y_radians,
            720.0,
            self.wind_velocity,
            self.time_sec,
        );
        let tessera_visible_foliage = plan.workgraph.foliage_result.total_visible() as usize;
        let tessera_dgf_blocks = plan.dgf_block_count;
        let tessera_bytes_per_tri = plan.dgf_bytes_per_triangle;
        self.last_tessera_plan = Some(plan);

        // 7. Zero-WAV Audio: ModalAudioGraph + KlankCanopySynth (trace_canopy_rays_causal).
        let listener_fwd = (camera.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
        let listener_up = (camera.rotation * Vec3::Y).normalize_or(Vec3::Y);
        let listener_right = (camera.rotation * Vec3::X).normalize_or(Vec3::X);
        self.modal_graph.set_listener(AudioListener3D {
            position: camera.position,
            velocity: Vec3::ZERO,
            forward: listener_fwd,
            up: listener_up,
        });
        if latest_modal_params.is_none()
            && let Some(first_coord) = self.cluster_cell_coords.first()
            && let Some(cell) = self.continuum.world_field.get_cell(*first_coord)
        {
            latest_modal_params = Some(self.modal_graph.update_causal_surface_from_palette(
                cell,
                &self.continuum.palette,
                &self.continuum.env,
                0.0,
            ));
        }
        self.modal_scratch_l.fill(0.0);
        self.modal_scratch_r.fill(0.0);
        self.modal_graph
            .process_block(&mut self.modal_scratch_l, &mut self.modal_scratch_r)
            .map_err(|e| format!("ModalAudioGraph::process_block failed: {e}"))?;
        for i in 0..MEGAWAVE_AUDIO_BLOCK_FRAMES {
            self.last_modal_audio_block[i] = [self.modal_scratch_l[i], self.modal_scratch_r[i]];
        }

        let canopy_report = trace_canopy_rays_causal(
            &self.canopy_bvh,
            &self.continuum.world_field,
            camera.position,
            listener_right,
            64,
            48.0,
        );
        self.last_canopy_report = canopy_report;
        let wind_drive = CanopyWindDrive {
            wind_speed_mps: wind_speed,
            lbm_vorticity_sq: (wind_speed * 0.45).powi(2),
            leaf_area_density: 1.0 + self.continuum.env.precip_rate * 0.1,
            pine_needle_density: 0.75,
            pine_needle_diameter_m: 0.0014,
        };
        self.canopy_synth.render_stereo_block(
            &wind_drive,
            &canopy_report,
            &mut self.last_canopy_audio_block,
        );

        let modal_audio_rms = stereo_rms(&self.last_modal_audio_block);
        let canopy_audio_rms = stereo_rms(&self.last_canopy_audio_block);

        Ok(MegawaveTickReceipt {
            tick: self.tick,
            world_field_digest: self.continuum.world_field.digest_fnv1a(),
            populated_cells: self.continuum.world_field.populated_cell_count(),
            continuum_field_sample: continuum_receipt.world_field_sample,
            cloth_modulation: continuum_receipt.cloth_modulation,
            continuum: continuum_receipt,
            surface_evals,
            contact_feedbacks,
            tessera_dgf_blocks,
            tessera_bytes_per_tri,
            tessera_visible_foliage,
            active_cave_portals: self.cave_portal_count,
            flora_cluster_count: self.flora_live_splats.len(),
            relightable_splat_count: self.relight_splats.len(),
            modal_audio_params: latest_modal_params,
            canopy_report,
            modal_audio_rms,
            canopy_audio_rms,
        })
    }

    /// Builds [`SplatRelightUniforms`] synchronized with the active camera and sun direction.
    #[must_use]
    pub fn build_relight_uniforms(&self, camera_pos: Vec3, sun_dir: Vec3) -> SplatRelightUniforms {
        let sdir = sun_dir.normalize_or(Vec3::new(0.45, 0.80, 0.39));
        SplatRelightUniforms {
            sun_dir_intensity: [sdir.x, sdir.y, sdir.z, 3.2],
            sun_color_ambient: [1.0, 0.95, 0.88, 0.38],
            haar_nrc_indirect: [0.22, 0.28, 0.36, 1.0],
            camera_pos_count: [
                camera_pos.x,
                camera_pos.y,
                camera_pos.z,
                self.relight_splats.len() as f32,
            ],
        }
    }
}

#[inline]
fn stereo_rms(pcm: &[[f32; 2]]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum: f32 = pcm.iter().map(|s| 0.5 * (s[0] * s[0] + s[1] * s[1])).sum();
    (sum / pcm.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn megawave_runtime_multi_step_rain_tire_fire_snow_couples_all_subsystems() {
        let origin = Vec3::new(0.0, 2.0, 0.0);
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let mut rt = MegawaveWorldRuntime::new(Some(&dev_wrap), 0x4D45_4741, origin)
            .expect("MegawaveWorldRuntime initializes");

        let mut cam = PerspectiveCamera3D::new(origin + Vec3::new(0.0, 2.2, 6.0), 60.0, 16.0 / 9.0);
        cam.look_at(origin, Vec3::Y);

        // Verify Tessera DGF-128 + Clipmap + Cave Portal hole sync
        assert!(!rt.tessera.dgf_pool.blocks.is_empty());
        assert!(rt.tessera.dgf_pool.bytes_per_triangle() <= 3.5);
        assert!(
            rt.terrain_grid
                .sample_height_with_holes(Vec2::new(origin.x, origin.z))
                .is_some()
        );
        let carved = rt.carve_cave_portal(origin, 2.5);
        assert!(carved > 0, "cave portal must carve terrain holes");
        assert!(
            rt.terrain_grid
                .sample_height_with_holes(Vec2::new(origin.x, origin.z))
                .is_none(),
            "physics/terrain query inside cave portal must return None"
        );

        let base_digest = rt.continuum.world_field.digest_fnv1a();
        let base_flora_albedo = rt.flora_live_splats[0].albedo();

        // Phase 1: Rain + Tire Rut Slip on MuddyLoam
        let loam_pos = origin + Vec3::new(-2.0, 0.0, 0.0);
        rt.enqueue_event(MegawaveCausalEvent::Rain {
            center: loam_pos,
            radius_m: 3.0,
            intensity: 0.9,
        });
        let r_rain = rt
            .step(Some(&dev_wrap), 1.0 / 60.0, &[], &cam)
            .expect("rain step succeeds");
        assert_ne!(r_rain.world_field_digest, base_digest);
        let loam_coord = rt.continuum.world_field.world_to_cell(loam_pos);
        let loam_after_rain = rt.continuum.world_field.get_cell(loam_coord).unwrap();
        assert!(
            loam_after_rain.moisture() > 0.85,
            "rain must saturate loam cell, got {}",
            loam_after_rain.moisture()
        );
        assert!(
            r_rain.continuum_field_sample.avg_moisture > 0.20
                && r_rain.continuum_field_sample.avg_liquid_fraction > 0.0,
            "sample={:?}",
            r_rain.continuum_field_sample
        );
        assert!(r_rain.canopy_audio_rms > 0.0);

        let mut wet_eval = None;
        for _ in 0..8 {
            rt.enqueue_event(MegawaveCausalEvent::TireRut {
                center: loam_pos,
                velocity: Vec3::new(9.5, 0.0, 2.5),
                load_n: 4_800.0,
                area_m2: 0.045,
            });
            let r = rt
                .step(Some(&dev_wrap), 1.0 / 60.0, &[], &cam)
                .expect("tire rut step succeeds");
            if let Some(ev) = r.surface_evals.first() {
                wet_eval = Some(*ev);
            }
            assert!(r.modal_audio_rms.is_finite());
        }
        let wet_eval = wet_eval.expect("tire rut evaluated SurfaceResponse");
        assert!(wet_eval.sinkage_m > 0.0, "muddy tire must sink");
        assert!(
            wet_eval.surface.rut_depth_m > 0.0,
            "tire must carve rut into WorldField"
        );

        let loam_coord = rt.continuum.world_field.world_to_cell(loam_pos);
        let loam_idx = rt
            .cluster_cell_coords
            .iter()
            .position(|&c| c == loam_coord)
            .expect("loam cell tracked in cluster_deltas");
        let loam_delta = rt.cluster_deltas[loam_idx];
        let [_, rut_disp_y] =
            foreplay_core::causal_field::unpack_f16x2(loam_delta.thermo_wet_char_rut_fp16[1]);
        assert!(
            rut_disp_y < 0.0,
            "ClusterProjectionDelta must encode negative rut_disp_y"
        );

        // Phase 2: Fire near DryPineNeedles + Spruce Flora
        let fire_pos = origin + Vec3::new(2.0, 0.0, 2.0);
        rt.enqueue_event(MegawaveCausalEvent::Fire {
            center: fire_pos,
            radius_m: 2.5,
            temperature_c: 620.0,
            fuel_boost: 0.5,
        });
        for _ in 0..15 {
            let r = rt
                .step(Some(&dev_wrap), 1.0 / 30.0, &[], &cam)
                .expect("fire step succeeds");
            assert!(r.continuum_field_sample.active_burn_cells > 0);
        }
        let fire_coord = rt.continuum.world_field.world_to_cell(fire_pos);
        let fire_cell = rt.continuum.world_field.get_cell(fire_coord).unwrap();
        assert!(fire_cell.temperature_c() > 220.0);
        assert!(fire_cell.carbonization() > 0.01);
        assert!(rt.flora_responses[0].char_blackening > 0.0);
        assert!(rt.flora_responses[0].ember_glow > 0.0);
        assert_ne!(rt.flora_live_splats[0].albedo(), base_flora_albedo);

        // Phase 3: Snow Carve on PowderSnow ridge
        let snow_start = origin + Vec3::new(-1.0, 0.0, -3.0);
        let snow_end = origin + Vec3::new(1.0, 0.0, -3.0);
        rt.enqueue_event(MegawaveCausalEvent::SnowCarve {
            start: snow_start,
            end: snow_end,
            half_width_m: 1.0,
            depth_m: 0.14,
            looseness_boost: 0.25,
        });
        let r_snow = rt
            .step(Some(&dev_wrap), 1.0 / 60.0, &[], &cam)
            .expect("snow carve step succeeds");
        assert!(r_snow.continuum_field_sample.snow_load > 0.0);
        assert!(r_snow.cloth_modulation.snow_load >= 0.0);
        assert!(r_snow.modal_audio_rms > 0.0 || r_snow.canopy_audio_rms > 0.0);
        assert!(r_snow.canopy_report.rays_traced >= 64);
        assert!(r_snow.relightable_splat_count == rt.relight_splats.len());
    }
}
