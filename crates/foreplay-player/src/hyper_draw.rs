// SPDX-License-Identifier: MPL-2.0
//! Offscreen and interactive presentation share the same game and rendering code.
use crate::{
    fernbank_grade::{FernbankGradeParams, FernbankGradePass},
    fernbank_vfx_pass::{FernbankVfxPass, sun_tint_for_sky},
    fernbank_world_population::{
        CookedPropKind, DEFAULT_POPULATION_SEED, FernbankWorldPopulation, PlacedCookedProp,
        PopulationCategory, default_island_height, is_road_or_track_corridor,
    },
    fernbank_world_props::{
        CookedMeshId, CookedPropMesh, EnemyModelArchetype, EnemyTelegraphState,
        FernbankWorldPropsPass, OceanWildlifeKind, PropVertex, VoyagerOpticModelKind,
        VoyagerWeaponModelKind, material_kind, parse_fpskin01_static,
    },
    fernbank_zones::{FernbankZone, zone_floor_height_at},
    hyper_actor::Residents,
    hyper_light::{Optics, sunlight},
    hyper_signs::Signs,
    showcase_draw::look_at,
};
use crate::{hyper_actor::HyperActor, hyper_geometry::HyperGeometry, hyper_land::Land};
use bevy_math::{Mat3, Mat4, Quat, Vec3, proj};
use foreplay_core::causal_field::{
    CausalClusterBinding16, ClusterProjectionDelta, ResponseCardGpu128, ResponsePalette,
};
use foreplay_core::rea_living_ecosystems::{
    BirdSpecies, OceanGpuTransform, OceanSpecies, SkyFlockOutput,
};
use foreplay_player::{
    asset_profile::{AssetProfile, AssetResolver},
    hyper::session::Campaign,
};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::gaussian_causal_splats::{
    CausalFieldUniforms, CausalGaussianSplat, CausalGaussianSplatPipeline, CausalMaterialKind,
    CausalShockwave, CausalSplatAnchor, MAX_CAUSAL_SHOCKWAVES, RelightableCausalSplat48,
    RelightableCausalSplatPipeline, SplatRelightUniforms,
};
use std::path::Path;
use wgpu::util::DeviceExt;
use wgpu::*;

#[path = "hyper_cable.rs"]
mod cable;
#[path = "hyper_climate.rs"]
pub(crate) mod climate;
#[path = "hyper_flora.rs"]
mod flora;
#[path = "hyper_wisp.rs"]
mod wisp;
const SAMPLES: u32 = 1;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Lens {
    pub eye: Vec3,
    pub focus: Vec3,
    pub fov: f32,
    pub hour: f64,
    pub time: f64,
}

#[path = "hyper_precache.rs"]
pub(crate) mod precache;

struct WaterfallLayerStaging {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    foam_weights: Vec<f32>,
    indices: Vec<u32>,
    alpha: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HyperDemoBossVisual {
    pub alive: bool,
    pub state: foreplay_sim::hyper_demo::MonsterState,
    pub attack: Option<foreplay_sim::hyper_demo::MonsterAttackKind>,
    pub position: Vec3,
    pub facing_xz: [f32; 2],
    pub hp_ratio: f32,
    pub poise_ratio: f32,
    pub telegraph_progress: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HyperDemoPondVisual {
    pub center: Vec3,
    pub radius_m: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HyperDemoGatherVisual {
    pub kind: foreplay_sim::hyper_demo::GatherResourceKind,
    pub position: Vec3,
    pub charges_remaining: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HyperDemoStationVisual {
    pub kind: foreplay_sim::hyper_demo::CraftingStationKind,
    pub position: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HyperDemoArrowVisual {
    pub position: Vec3,
    pub velocity: Vec3,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HyperDemoLootVisual {
    pub position: Vec3,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct HyperDemoSceneSnapshot {
    pub pond: Option<HyperDemoPondVisual>,
    pub boss: Option<HyperDemoBossVisual>,
    pub gather_spots: Vec<HyperDemoGatherVisual>,
    pub stations: Vec<HyperDemoStationVisual>,
    pub arrows: Vec<HyperDemoArrowVisual>,
    pub loot_drops: Vec<HyperDemoLootVisual>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FernbankVoyagerViewState {
    pub show_viewmodel: bool,
    pub weapon: VoyagerWeaponModelKind,
    pub optic: VoyagerOpticModelKind,
    pub optic_idx: u8,
    pub ads_blend: f32,
    pub recoil: f32,
}

impl Default for FernbankVoyagerViewState {
    fn default() -> Self {
        Self {
            show_viewmodel: false,
            weapon: VoyagerWeaponModelKind::Carbine,
            optic: VoyagerOpticModelKind::IronSights,
            optic_idx: 0,
            ads_blend: 0.0,
            recoil: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FernbankCookedPoseSnapshot {
    pub vehicle_archetype: crate::fernbank_vehicles::VehicleArchetype,
    pub vehicle_pos: [f32; 3],
    pub vehicle_yaw_rad: f32,
    pub vehicle_pitch_rad: f32,
    pub vehicle_roll_rad: f32,
    pub vehicle_ride_height_m: f32,
    pub snowboard_pos: [f32; 3],
    pub snowboard_yaw_rad: f32,
    pub snowboard_pitch_rad: f32,
    pub snowboard_roll_rad: f32,
    pub skateboard_pos: [f32; 3],
    pub skateboard_yaw_rad: f32,
    pub skateboard_pitch_rad: f32,
    pub skateboard_roll_rad: f32,
    pub water_surface_y: f32,
}

fn discover_fernbank_props_dir(overrides: &AssetResolver) -> Option<std::path::PathBuf> {
    if let Some(p) = overrides
        .override_root()
        .map(|r| r.join("props"))
        .filter(|p| p.is_dir())
    {
        return Some(p);
    }
    let rel = std::path::Path::new("port_mounts/fernbank/props");
    if rel.is_dir() {
        return Some(rel.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            let cand = anc.join("port_mounts/fernbank/props");
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }
    let manifest_cand =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/fernbank/props");
    manifest_cand.is_dir().then_some(manifest_cand)
}

fn cooked_mesh_id_for_prop(kind: CookedPropKind) -> Option<CookedMeshId> {
    match kind {
        CookedPropKind::CityDodgeChallenger => Some(CookedMeshId::VehicleChallenger),
        CookedPropKind::CityBmw1m => Some(CookedMeshId::VehicleBmw1m),
        CookedPropKind::CityGuntruck => Some(CookedMeshId::VehicleGuntruck),
        CookedPropKind::VoyagerUrgiCarbine => Some(CookedMeshId::WeaponUrgiCarbine),
        CookedPropKind::VoyagerSniperRifle => Some(CookedMeshId::WeaponSniperRifle),
        CookedPropKind::VoyagerBenelliShotgun => Some(CookedMeshId::WeaponBenelliShotgun),
        CookedPropKind::VoyagerMp7Smg => Some(CookedMeshId::WeaponMp7Smg),
        CookedPropKind::VoyagerPaintballCarbine => Some(CookedMeshId::WeaponPaintballCarbine),
        CookedPropKind::VoyagerNighthawkDrone => Some(CookedMeshId::VoyagerNighthawkDrone),
        CookedPropKind::GreatHammerheadShark => Some(CookedMeshId::WildlifeHammerheadShark),
        CookedPropKind::SeaTurtle => Some(CookedMeshId::WildlifeSeaTurtle),
        CookedPropKind::XTrickySnowboard => Some(CookedMeshId::SportSnowboard),
        CookedPropKind::Skate3CarbonSkateboard => Some(CookedMeshId::SportSkateboard),
        CookedPropKind::CoastalYacht => Some(CookedMeshId::CoastalYacht),
        CookedPropKind::Buoy => Some(CookedMeshId::CoastalBuoy),
        _ => None,
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ExtraPropMaterialEntry {
    #[serde(default = "default_extra_tint")]
    tint: [f32; 3],
    #[serde(default)]
    metallic: f32,
    #[serde(default = "default_extra_roughness")]
    roughness: f32,
    #[serde(default)]
    albedo_png: Option<String>,
}

fn default_extra_tint() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_extra_roughness() -> f32 {
    0.55
}

type ExtraCookedMeshMap = std::collections::HashMap<CookedPropKind, CookedPropMesh>;

static EXTRA_COOKED_MESH_CACHE: std::sync::OnceLock<
    std::sync::Mutex<
        std::collections::BTreeMap<std::path::PathBuf, std::sync::Arc<ExtraCookedMeshMap>>,
    >,
> = std::sync::OnceLock::new();

fn extra_prop_tri_budget(kind: CookedPropKind) -> usize {
    match kind {
        CookedPropKind::CoastalFern
        | CookedPropKind::CoastalAnthurium
        | CookedPropKind::CoastalShrubSorrel => 60,
        CookedPropKind::CoastalPachiraTree => 140,
        CookedPropKind::CoastalHeliGriffon
        | CookedPropKind::CoastalJetF15
        | CookedPropKind::FlamingoFloatie
        | CookedPropKind::DuckFloatie
        | CookedPropKind::SharkFloatie
        | CookedPropKind::HammerheadRigged
        | CookedPropKind::RealisticShark => 400,
        _ => 240,
    }
}

fn srgb_byte_to_linear(v: u8) -> f32 {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let lut = LUT.get_or_init(|| std::array::from_fn(|i| (i as f32 / 255.0).powf(2.2)));
    lut[usize::from(v)]
}

fn sample_srgb_image_linear(img: &image::RgbaImage, uv: [f32; 2]) -> [f32; 3] {
    let w = img.width().max(1);
    let h = img.height().max(1);
    let u = uv[0].rem_euclid(1.0);
    let v = uv[1].rem_euclid(1.0);
    let px = ((u * (w as f32)) as u32).min(w - 1);
    let py = ((v * (h as f32)) as u32).min(h - 1);
    let p = img.get_pixel(px, py).0;
    [
        srgb_byte_to_linear(p[0]),
        srgb_byte_to_linear(p[1]),
        srgb_byte_to_linear(p[2]),
    ]
}

struct PendingPngSample {
    prop_idx: usize,
    vert_idx: u32,
    uv: [f32; 2],
    tint: [f32; 3],
}

/// Decimates and normalizes one extra prop before any PNG decode, preserving original-AABB
/// normalization and last-submesh-wins vertex attributes, and queues only surviving vertices
/// whose owning submesh references an `albedo_png`.
fn stage_decimated_extra_prop(
    kind: CookedPropKind,
    mesh: CookedPropMesh,
    materials: &std::collections::HashMap<u32, ExtraPropMaterialEntry>,
    prop_idx: usize,
    png_jobs: &mut std::collections::HashMap<String, Vec<PendingPngSample>>,
) -> CookedPropMesh {
    let default_kind = match kind {
        CookedPropKind::CityFutureMotorbike => material_kind::CAR_PAINT,
        CookedPropKind::CoastalHeliGriffon
        | CookedPropKind::CoastalJetF15
        | CookedPropKind::VoyagerProximityMine
        | CookedPropKind::VoyagerRpg7Launcher => material_kind::BRUSHED_STEEL,
        _ => material_kind::GENERIC_PBR,
    };

    // Preserve exact pre-decimation AABB normalization semantics.
    let mn = Vec3::from_array(mesh.aabb_min);
    let mx = Vec3::from_array(mesh.aabb_max);
    let span = (mx - mn).max(Vec3::splat(1e-3));
    let center_xyz = (mn + mx) * 0.5;
    let center_xz = Vec3::new(center_xyz.x, mn.y, center_xyz.z);

    let target = kind.target_extent_m();
    let (pivot, rot, scale) = match kind {
        CookedPropKind::CoastalHeliGriffon => (
            center_xyz,
            Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
            target / span.x.max(span.z),
        ),
        CookedPropKind::CoastalJetF15 => (
            center_xyz,
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            target / span.x.max(span.z),
        ),
        CookedPropKind::FlamingoFloatie
        | CookedPropKind::DuckFloatie
        | CookedPropKind::SharkFloatie => (
            Vec3::new(center_xyz.x, mn.y + 0.30 * span.y, center_xyz.z),
            Quat::IDENTITY,
            target / span.x.max(span.y).max(span.z),
        ),
        CookedPropKind::HammerheadRigged | CookedPropKind::RealisticShark => (
            center_xyz,
            Quat::from_rotation_y(std::f32::consts::PI),
            target / span.z.max(span.x),
        ),
        CookedPropKind::VoyagerRpg7Launcher => {
            (center_xyz, Quat::IDENTITY, target / span.z.max(span.x))
        }
        _ if kind.category() == PopulationCategory::CharacterCrowd => {
            (center_xz, Quat::IDENTITY, target / span.y.max(0.5))
        }
        _ => (
            center_xz,
            Quat::IDENTITY,
            target / span.x.max(span.y).max(span.z),
        ),
    };
    let norm_mat = Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot, Vec3::ZERO)
        * Mat4::from_translation(-pivot);
    let nmat = Mat3::from_mat4(norm_mat);

    let budget = extra_prop_tri_budget(kind);
    let total_tris = mesh.indices.len() / 3;
    let stride = if total_tris > budget {
        total_tris.div_ceil(budget)
    } else {
        1
    };

    let nv = mesh.positions.len();
    let mut remap = vec![u32::MAX; nv];
    let est_verts = budget.saturating_mul(3).min(nv);
    let mut out_pos = Vec::with_capacity(est_verts);
    let mut out_norm = Vec::with_capacity(est_verts);
    let mut out_uv = Vec::with_capacity(est_verts);
    let mut out_col = Vec::with_capacity(est_verts);
    let mut out_rough = Vec::with_capacity(est_verts);
    let mut out_metal = Vec::with_capacity(est_verts);
    let mut out_emis = Vec::with_capacity(est_verts);
    let mut out_kind = Vec::with_capacity(est_verts);
    let mut out_ix = Vec::with_capacity(budget.saturating_mul(3).min(mesh.indices.len()));
    let mut out_mn = Vec3::splat(f32::INFINITY);
    let mut out_mx = Vec3::splat(f32::NEG_INFINITY);

    for (ti, tri) in mesh.indices.chunks_exact(3).enumerate() {
        if stride > 1 && !ti.is_multiple_of(stride) && ti + 1 != total_tris {
            continue;
        }
        for &raw_i in tri {
            let old = raw_i as usize;
            if old >= nv {
                continue;
            }
            let mapped = if remap[old] == u32::MAX {
                let next = out_pos.len() as u32;
                remap[old] = next;
                let tp = norm_mat.transform_point3(Vec3::from_array(mesh.positions[old]));
                let tn = (nmat * Vec3::from_array(mesh.normals[old]))
                    .try_normalize()
                    .unwrap_or(Vec3::Y);
                out_mn = out_mn.min(tp);
                out_mx = out_mx.max(tp);
                out_pos.push(tp.to_array());
                out_norm.push(tn.to_array());
                out_uv.push(mesh.uvs[old]);
                out_col.push(mesh.colors[old]);
                out_rough.push(mesh.roughness[old]);
                out_metal.push(mesh.metallic[old]);
                out_emis.push(mesh.emissive[old]);
                out_kind.push(mesh.material_kinds[old]);
                next
            } else {
                remap[old]
            };
            out_ix.push(mapped);
        }
    }

    // Track exact last-submesh ownership across all submeshes (including vertices shared
    // with dropped triangles of a later submesh) without decoding any textures.
    let mut owner_sub = vec![u32::MAX; out_pos.len()];
    for (si, sub) in mesh.submeshes.iter().enumerate() {
        for &idx in &mesh.indices[sub.index_range.clone()] {
            let old = idx as usize;
            if old < nv {
                let mapped = remap[old];
                if mapped != u32::MAX {
                    owner_sub[mapped as usize] = si as u32;
                }
            }
        }
    }

    for (new_vi, &sub_idx) in owner_sub.iter().enumerate() {
        if sub_idx == u32::MAX {
            continue;
        }
        let sub = &mesh.submeshes[sub_idx as usize];
        let entry = materials.get(&sub.material_id);
        let tint = entry.map_or([0.76, 0.78, 0.82], |m| m.tint);
        let metallic = entry.map_or(0.15, |m| m.metallic.clamp(0.0, 1.0));
        let roughness = entry.map_or(0.55, |m| m.roughness.clamp(0.04, 1.0));
        out_col[new_vi] = [
            tint[0].clamp(0.0, 2.0),
            tint[1].clamp(0.0, 2.0),
            tint[2].clamp(0.0, 2.0),
        ];
        out_rough[new_vi] = roughness;
        out_metal[new_vi] = metallic;
        out_emis[new_vi] = 0.0;
        out_kind[new_vi] = default_kind;
        if let Some(name) = entry
            .and_then(|m| m.albedo_png.as_deref())
            .filter(|name| !name.is_empty() && !name.contains("..") && !name.contains('/'))
        {
            png_jobs
                .entry(name.to_owned())
                .or_default()
                .push(PendingPngSample {
                    prop_idx,
                    vert_idx: new_vi as u32,
                    uv: out_uv[new_vi],
                    tint,
                });
        }
    }

    CookedPropMesh {
        positions: out_pos,
        normals: out_norm,
        uvs: out_uv,
        indices: out_ix.clone(),
        submeshes: vec![crate::fernbank_world_props::CookedPropSubmesh {
            material_id: 0,
            index_range: 0..out_ix.len(),
        }],
        colors: out_col,
        roughness: out_rough,
        metallic: out_metal,
        emissive: out_emis,
        material_kinds: out_kind,
        aabb_min: if out_mn.is_finite() {
            out_mn.to_array()
        } else {
            [0.0; 3]
        },
        aabb_max: if out_mx.is_finite() {
            out_mx.to_array()
        } else {
            [0.0; 3]
        },
    }
}

fn load_extra_cooked_meshes_uncached(props_dir: &Path) -> ExtraCookedMeshMap {
    let materials: std::collections::HashMap<u32, ExtraPropMaterialEntry> =
        std::fs::read(props_dir.join("materials.json"))
            .ok()
            .and_then(|bytes| {
                serde_json::from_slice::<std::collections::HashMap<String, ExtraPropMaterialEntry>>(
                    &bytes,
                )
                .ok()
            })
            .map(|raw| {
                raw.into_iter()
                    .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
                    .collect()
            })
            .unwrap_or_default();

    // Phase 1: decimate and normalize all extra props first (drops raw .fpa buffers immediately;
    // queues only surviving vertices whose owning submesh references an albedo PNG).
    let mut staged: Vec<(CookedPropKind, CookedPropMesh)> = Vec::new();
    let mut png_jobs: std::collections::HashMap<String, Vec<PendingPngSample>> =
        std::collections::HashMap::new();
    for &kind in &CookedPropKind::ALL {
        if cooked_mesh_id_for_prop(kind).is_some() {
            continue;
        }
        let path = props_dir.join(kind.filename());
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Some(parsed) = parse_fpskin01_static(&bytes) else {
            continue;
        };
        let prop_idx = staged.len();
        let processed =
            stage_decimated_extra_prop(kind, parsed, &materials, prop_idx, &mut png_jobs);
        staged.push((kind, processed));
    }

    // Phase 2: stream-decode each referenced PNG at most once, sample only surviving vertices,
    // and drop each RgbaImage immediately. Cap concurrent large (>2 MiB) PNG decodes at 2 so
    // 4096x4096 (64 MiB raw) character textures never spike RSS past ~128-144 MiB.
    if !png_jobs.is_empty() {
        let mut small_jobs: Vec<(String, Vec<PendingPngSample>)> = Vec::new();
        let mut large_jobs: Vec<(String, Vec<PendingPngSample>)> = Vec::new();
        for (name, samples) in png_jobs {
            let file_len = std::fs::metadata(props_dir.join(&name)).map_or(0, |m| m.len());
            if file_len >= 2 * 1024 * 1024 {
                large_jobs.push((name, samples));
            } else {
                small_jobs.push((name, samples));
            }
        }
        let sample_batch =
            |jobs: &[(String, Vec<PendingPngSample>)], max_threads: usize| -> Vec<(usize, u32, [f32; 3])> {
                if jobs.is_empty() {
                    return Vec::new();
                }
                let next = std::sync::atomic::AtomicUsize::new(0);
                let threads = std::thread::available_parallelism()
                    .map_or(2, |n| n.get().clamp(1, max_threads))
                    .min(jobs.len());
                let mut out_slots: Vec<Vec<(usize, u32, [f32; 3])>> = vec![Vec::new(); threads];
                std::thread::scope(|scope| {
                    for slot in &mut out_slots {
                        let next_ref = &next;
                        scope.spawn(move || {
                            loop {
                                let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some((name, samples)) = jobs.get(idx) else {
                                    break;
                                };
                                let Ok(bytes) = std::fs::read(props_dir.join(name)) else {
                                    continue;
                                };
                                let Ok(im) = image::load_from_memory(&bytes) else {
                                    continue;
                                };
                                drop(bytes);
                                let rgba = im.into_rgba8();
                                for s in samples {
                                    let base = sample_srgb_image_linear(&rgba, s.uv);
                                    slot.push((
                                        s.prop_idx,
                                        s.vert_idx,
                                        [
                                            (base[0] * s.tint[0]).clamp(0.0, 2.0),
                                            (base[1] * s.tint[1]).clamp(0.0, 2.0),
                                            (base[2] * s.tint[2]).clamp(0.0, 2.0),
                                        ],
                                    ));
                                }
                                drop(rgba);
                            }
                        });
                    }
                });
                let total = out_slots.iter().map(Vec::len).sum();
                let mut merged = Vec::with_capacity(total);
                for mut part in out_slots {
                    merged.append(&mut part);
                }
                merged
            };

        for (prop_idx, vert_idx, color) in sample_batch(&small_jobs, 4) {
            staged[prop_idx].1.colors[vert_idx as usize] = color;
        }
        for (prop_idx, vert_idx, color) in sample_batch(&large_jobs, 2) {
            staged[prop_idx].1.colors[vert_idx as usize] = color;
        }
    }

    let mut map = std::collections::HashMap::with_capacity(staged.len());
    for (kind, processed) in staged {
        if !processed.positions.is_empty() && processed.indices.len() >= 3 {
            map.insert(kind, processed);
        }
    }
    map
}

fn load_or_get_extra_cooked_meshes(props_dir: &Path) -> std::sync::Arc<ExtraCookedMeshMap> {
    let key = props_dir
        .canonicalize()
        .unwrap_or_else(|_| props_dir.to_path_buf());
    let cache = EXTRA_COOKED_MESH_CACHE.get_or_init(|| std::sync::Mutex::new(Default::default()));
    if let Ok(guard) = cache.lock()
        && let Some(existing) = guard.get(&key)
    {
        return std::sync::Arc::clone(existing);
    }

    let arc = std::sync::Arc::new(load_extra_cooked_meshes_uncached(props_dir));
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, std::sync::Arc::clone(&arc));
    }
    arc
}

fn fernbank_fluid_particle_emitters(
    water_y: f32,
) -> [foreplay_render::fluid_particles_gpu::FluidParticleEmitter; 10] {
    use foreplay_render::fluid_particles_gpu::FluidParticleEmitter;
    [
        FluidParticleEmitter::waterfall_crest(
            [142.0, 36.5, -88.0],
            [-2.4, 0.0, 1.7],
            [0.58, -0.45, 0.8146],
            5.8,
            0.85,
            0.42,
        ),
        FluidParticleEmitter::flood_rapids(
            [136.2, 36.9, -96.1],
            [-2.0, 0.0, 1.4],
            [0.58, -0.10, 0.8146],
            4.2,
            0.65,
        ),
        FluidParticleEmitter::ledge_impact(
            [142.4, 31.4, -85.8],
            [-1.8, 0.0, 1.3],
            [0.58, 0.45, 0.8146],
            5.2,
            0.75,
        ),
        FluidParticleEmitter::ledge_impact(
            [145.4, 21.5, -83.2],
            [-2.2, 0.0, 1.6],
            [0.58, 0.52, 0.8146],
            6.4,
            0.90,
        ),
        FluidParticleEmitter::plunge_pool_boil([148.72, 2.5, -78.56], 4.8, 4.6, 0.76),
        FluidParticleEmitter::plunge_pool_boil([148.72, 4.95, -78.56], 5.6, 3.8, 0.82),
        FluidParticleEmitter::surf_roller(
            [234.0, water_y + 0.40, -25.0],
            [0.0, 0.0, 28.0],
            [-0.85, 0.52, 0.0],
            4.2,
            1.2,
        ),
        FluidParticleEmitter::surf_roller(
            [-24.0, water_y + 0.40, -196.0],
            [32.0, 0.0, 0.0],
            [0.0, 0.52, 0.85],
            4.0,
            1.2,
        ),
        FluidParticleEmitter::wade_splash([150.5, 4.95, -73.0], [1.2, 1.6], 3.4, 0.55),
        FluidParticleEmitter::wade_splash([238.5, water_y + 0.08, -32.0], [-1.4, 0.8], 3.2, 0.55),
    ]
}

fn fernbank_fluid_flux_waterfall_rock_placements() -> Vec<(CookedMeshId, Mat4, Option<[f32; 3]>)> {
    let site = crate::fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook();
    let lip = Vec3::from_array(site.cliff_lip_pos);
    let outward = Vec3::from_array(site.outward_dir);
    let right = Vec3::from_array(site.lateral_right());
    let gorge_yaw = site.outward_dir[0].atan2(site.outward_dir[2]);
    let pool_w = (site.plunge_pool_pos[0] - site.cliff_lip_pos[0]) * site.outward_dir[0]
        + (site.plunge_pool_pos[2] - site.cliff_lip_pos[2]) * site.outward_dir[2];

    let local_mat = |u: f32, y: f32, w: f32, yaw: f32, pitch: f32, roll: f32, scale: f32| -> Mat4 {
        let pos = (lip + right * u + outward * w).with_y(y);
        let rot = Quat::from_rotation_y(gorge_yaw + yaw)
            * Quat::from_rotation_x(pitch)
            * Quat::from_rotation_z(roll);
        Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot, pos)
    };

    let wet_dark = Some([0.66, 0.70, 0.74]);
    let wet_slate = Some([0.62, 0.68, 0.73]);
    let damp_basalt = Some([0.74, 0.77, 0.80]);

    let mut rocks = Vec::with_capacity(30);

    // 1. Waterfall Crest ([142.0, 36.5, -88.0]): left & right cliff jaw outcrops + spillway boulders.
    rocks.push((
        CookedMeshId::FluidFluxRevealRock2,
        local_mat(-5.6, 35.2, -0.8, 0.35, 0.55, -0.45, 2.8),
        damp_basalt,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock1,
        local_mat(-4.9, 35.8, -2.6, -0.45, 0.32, -0.25, 2.4),
        None,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRiverRock,
        local_mat(-4.2, 36.15, -1.2, 0.80, 0.12, -0.10, 3.8),
        wet_dark,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock2,
        local_mat(4.6, 35.1, 0.1, -0.40, 0.52, 0.48, 2.5),
        damp_basalt,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRiverRock,
        local_mat(4.2, 36.15, -1.5, -0.65, 0.10, 0.12, 3.5),
        wet_dark,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRiverRock,
        local_mat(0.4, 35.95, -0.8, 0.25, 0.08, 0.06, 2.8),
        wet_slate,
    ));

    // 2. Mid-Cascade Ledges: upper/lower shatter outcrops, cheek shelves & lower gorge buttresses.
    rocks.push((
        CookedMeshId::FluidFluxRevealRock1,
        local_mat(-1.4, 29.8, 1.4, 0.15, 0.38, -0.18, 2.4),
        wet_slate,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRiverRock,
        local_mat(0.2, 30.8, 2.0, -0.35, 0.22, 0.14, 3.4),
        wet_slate,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock2,
        local_mat(-5.6, 26.2, 2.4, 0.60, 0.35, -0.78, 3.2),
        damp_basalt,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock1,
        local_mat(-4.6, 23.6, 3.6, -0.50, 0.45, -0.62, 2.6),
        wet_dark,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock2,
        local_mat(5.6, 21.8, 3.0, -0.55, 0.32, 0.75, 3.1),
        damp_basalt,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock1,
        local_mat(4.7, 19.6, 4.2, 0.45, 0.40, 0.58, 2.5),
        wet_dark,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock1,
        local_mat(1.2, 17.6, 3.8, -0.20, 0.42, 0.16, 2.7),
        wet_slate,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRiverRock,
        local_mat(-0.4, 18.4, 4.5, 0.50, 0.25, -0.15, 3.8),
        wet_slate,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock2,
        local_mat(-6.2, 12.2, 5.4, 0.40, 0.28, -0.82, 3.6),
        None,
    ));
    rocks.push((
        CookedMeshId::FluidFluxRevealRock2,
        local_mat(6.4, 11.4, 5.2, -0.42, 0.25, 0.80, 3.5),
        None,
    ));

    // 3. Plunge-Pool Rim ([148.72, 2.5, -78.56]): jagged cliff-base outcrops & wet river boulders.
    // Seated around y=3.8..4.5 so tilted outcrops anchor into the 2.5m basin and rise above the 4.8m shore.
    const RIM_SPECS: [(CookedMeshId, f32, f32, f32, f32, f32, f32, bool); 8] = [
        (
            CookedMeshId::FluidFluxRevealRock2,
            -2.55,
            11.4,
            4.1,
            0.52,
            -0.38,
            3.8,
            true,
        ),
        (
            CookedMeshId::FluidFluxRevealRock1,
            -1.95,
            11.0,
            4.0,
            0.65,
            -0.45,
            4.8,
            false,
        ),
        (
            CookedMeshId::FluidFluxRevealRock2,
            -1.25,
            11.8,
            4.2,
            0.48,
            -0.52,
            4.0,
            true,
        ),
        (
            CookedMeshId::FluidFluxRevealRock1,
            -0.68,
            12.6,
            4.3,
            0.44,
            -0.36,
            4.5,
            false,
        ),
        (
            CookedMeshId::FluidFluxRevealRock1,
            0.68,
            12.4,
            4.3,
            0.46,
            0.38,
            4.5,
            false,
        ),
        (
            CookedMeshId::FluidFluxRevealRock2,
            1.25,
            11.6,
            4.2,
            0.50,
            0.50,
            4.1,
            true,
        ),
        (
            CookedMeshId::FluidFluxRevealRock1,
            1.95,
            11.2,
            4.0,
            0.62,
            0.44,
            4.7,
            false,
        ),
        (
            CookedMeshId::FluidFluxRevealRock2,
            2.55,
            11.5,
            4.1,
            0.54,
            0.36,
            3.7,
            true,
        ),
    ];
    for (idx, (cid, theta, ring_r, base_y, pitch, roll, scale, damp)) in
        RIM_SPECS.into_iter().enumerate()
    {
        let u = theta.sin() * ring_r;
        let w = pool_w + theta.cos() * ring_r;
        let yaw = theta + if idx % 2 == 0 { 0.35 } else { -0.45 };
        rocks.push((
            cid,
            local_mat(u, base_y, w, yaw, pitch, roll, scale),
            damp.then_some([0.74, 0.77, 0.80]),
        ));
    }

    const RIVER_BOULDERS: [(f32, f32, f32, f32, f32); 6] = [
        (-0.48, 9.8, 4.55, 0.25, 5.4),
        (-1.55, 9.4, 4.35, -0.55, 6.2),
        (-2.25, 8.8, 4.20, 0.90, 5.8),
        (0.48, 9.8, 4.55, -0.30, 5.2),
        (1.55, 9.5, 4.35, 0.65, 6.0),
        (2.25, 8.9, 4.20, -0.85, 5.6),
    ];
    for (theta, ring_r, base_y, yaw, scale) in RIVER_BOULDERS {
        let u = theta.sin() * ring_r;
        let w = pool_w + theta.cos() * ring_r;
        rocks.push((
            CookedMeshId::FluidFluxRiverRock,
            local_mat(u, base_y, w, yaw, 0.14, -0.10, scale),
            wet_slate,
        ));
    }

    rocks
}

fn fernbank_fluid_flux_boat_placements(water_y: f32, time_s: f32) -> Vec<(Mat4, Option<[f32; 3]>)> {
    const BOAT_ANCHORS: [([f32; 2], f32, f32, f32); 3] = [
        // Calm East Coastal Lagoon (visible along SE coastal horizon & lagoon beach).
        ([249.5, -56.0], -0.42, 1.15, 0.3),
        // East Coastal Bay open channel straight along Waterfall Overlook SE sightline.
        ([253.0, 20.0], 0.85, 1.20, 1.8),
        // North-West Coastal Bay harbor cove.
        ([-68.0, -192.0], -1.15, 1.15, 3.4),
    ];
    BOAT_ANCHORS
        .into_iter()
        .map(|([bx, bz], base_yaw, scale, phase)| {
            let t = if time_s.is_finite() { time_s } else { 0.0 };
            let heave = (t * 1.05 + phase).sin() * 0.085 + (t * 1.82 + phase * 1.3).cos() * 0.025;
            let roll = (t * 0.88 + phase * 0.7).cos() * 0.045;
            let pitch = (t * 0.96 + phase * 1.1).sin() * 0.032;
            let yaw = base_yaw + (t * 0.32 + phase).sin() * 0.04;
            let rot = Quat::from_rotation_y(yaw)
                * Quat::from_rotation_x(pitch)
                * Quat::from_rotation_z(roll);
            let model = Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                rot,
                Vec3::new(bx, water_y + heave, bz),
            );
            (model, None)
        })
        .collect()
}

fn append_fernbank_fluid_flux_lagoon_palms(
    out: &mut Vec<(CookedMeshId, Mat4, Option<[f32; 3]>)>,
    water_y: f32,
    mut terrain_height_at: impl FnMut(f32, f32) -> f32,
) {
    const PALM_SHORE_SPOTS: [([f32; 2], f32, f32, f32, f32, [f32; 3]); 17] = [
        // East Coastal Lagoon west sandy shore.
        ([226.5, -72.0], 0.45, 0.04, -0.05, 0.72, [0.96, 1.03, 0.92]),
        ([225.0, -54.0], -1.10, -0.03, 0.06, 0.78, [1.02, 1.05, 0.94]),
        ([223.8, -36.0], 2.15, 0.05, 0.03, 0.68, [0.94, 1.00, 0.90]),
        (
            [223.5, -18.0],
            -2.40,
            -0.04,
            -0.05,
            0.82,
            [1.00, 1.04, 0.95],
        ),
        ([224.0, 2.0], 0.90, 0.03, 0.04, 0.74, [0.97, 1.02, 0.91]),
        ([223.8, 22.0], -0.65, -0.05, -0.03, 0.79, [1.01, 1.05, 0.93]),
        ([223.5, 44.0], 1.75, 0.04, 0.05, 0.70, [0.95, 1.01, 0.90]),
        ([222.8, 64.0], -1.85, -0.03, 0.04, 0.76, [0.99, 1.03, 0.92]),
        // East Coastal Lagoon eastern barrier spit.
        ([266.8, -78.0], 2.55, 0.05, -0.06, 0.66, [0.96, 1.02, 0.90]),
        ([266.0, -60.0], -2.10, -0.04, 0.05, 0.71, [1.00, 1.04, 0.94]),
        ([266.5, -84.0], 0.25, 0.06, 0.03, 0.62, [0.94, 0.99, 0.88]),
        // North-West Coastal Bay shoreline dunes.
        ([-44.0, -166.0], 1.15, 0.04, -0.04, 0.74, [0.98, 1.03, 0.93]),
        (
            [156.0, -196.0],
            -0.85,
            -0.03,
            0.05,
            0.77,
            [1.01, 1.04, 0.94],
        ),
        ([186.0, -186.0], 2.20, 0.05, 0.03, 0.72, [0.96, 1.01, 0.91]),
        // Plunge Lagoon coastal hillside framing.
        ([164.0, -72.0], -1.45, 0.04, -0.04, 0.76, [0.95, 1.03, 0.92]),
        ([166.0, -84.0], 0.75, -0.03, 0.05, 0.81, [1.00, 1.05, 0.94]),
        ([158.0, -64.0], 2.40, 0.04, 0.03, 0.71, [0.94, 1.00, 0.90]),
    ];

    for ([px, pz], yaw, pitch, roll, scale, tint) in PALM_SHORE_SPOTS {
        if is_road_or_track_corridor(px, pz) {
            continue;
        }
        let y = terrain_height_at(px, pz);
        if !y.is_finite() || y < water_y + 0.25 {
            continue;
        }
        let rot =
            Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll);
        let model =
            Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot, Vec3::new(px, y, pz));
        out.push((CookedMeshId::FluidFluxPalm, model, Some(tint)));
    }
}

fn vehicle_model_matrix(
    pos: [f32; 3],
    yaw_rad: f32,
    pitch_rad: f32,
    roll_rad: f32,
    ride_height_m: f32,
) -> Mat4 {
    let (sy, cy) = yaw_rad.sin_cos();
    let (sp, cp) = pitch_rad.sin_cos();
    let (sr, cr) = roll_rad.sin_cos();
    // Right-handed Y-up vehicle frame matching cooked `.fpa` meshes (+Z forward, +X left, +Y up).
    let f0 = Vec3::new(-sy, 0.0, cy);
    let r0 = Vec3::new(-cy, 0.0, -sy);
    let u0 = Vec3::Y;
    let f1 = (f0 * cp + u0 * sp).normalize_or(Vec3::Z);
    let u1 = (u0 * cp - f0 * sp).normalize_or(Vec3::Y);
    let u2 = (r0 * sr + u1 * cr).normalize_or(Vec3::Y);
    let l2 = u2.cross(f1).normalize_or(Vec3::X);
    let origin = Vec3::from_array(pos) - u2 * ride_height_m;
    Mat4::from_cols(
        l2.extend(0.0),
        u2.extend(0.0),
        f1.extend(0.0),
        origin.extend(1.0),
    )
}

const INITIAL_FERNBANK_CAUSAL_SPLAT_CAPACITY: usize = 4_096;
const MAX_FERNBANK_CAUSAL_SPLAT_CAPACITY: usize = 1_048_576;

fn supports_gpu_causal_splats(device: &Device) -> bool {
    let limits = device.limits();
    limits.max_storage_buffers_per_shader_stage >= 6
        && limits.max_storage_textures_per_shader_stage >= 1
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct DepthToVisbufUniform {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct AgeFadeUniform {
    splat_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct SplatCompositeUniform {
    apply_srgb: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FallbackCausalCameraUniform {
    view_proj: [[f32; 4]; 4],
    eye_srgb: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct FallbackLiveCausalSplat {
    pos_opacity: [f32; 4],
    axis_u_len: [f32; 4],
    color_minor: [f32; 4],
}

const FERNBANK_CAUSAL_GPU_HELPERS_WGSL: &str = r#"
struct DepthToVisbufUniform {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> depth_u: DepthToVisbufUniform;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> visbuf_rw: array<vec2<u32>>;

@compute @workgroup_size(8, 8, 1)
fn cs_depth_to_visbuf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= depth_u.width || py >= depth_u.height) {
        return;
    }
    let d = clamp(textureLoad(depth_tex, vec2<i32>(i32(px), i32(py)), 0), 0.0, 1.0);
    let depth_u24 = select(u32(round(d * 16777214.0)), 0x00FFFFFFu, d >= 0.999999);
    visbuf_rw[py * depth_u.width + px] = vec2<u32>(0u, depth_u24 << 8u);
}

struct AgeFadeUniform {
    splat_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct CausalGaussianSplat {
    pos_age: vec4<f32>,
    vel_damping: vec4<f32>,
    scale_opacity: vec4<f32>,
    rot_color_mat: vec4<u32>,
};

@group(0) @binding(0) var<uniform> fade_u: AgeFadeUniform;
@group(0) @binding(1) var<storage, read_write> splats_rw: array<CausalGaussianSplat>;
@group(0) @binding(2) var<storage, read> max_ages_ro: array<f32>;
@group(0) @binding(3) var<storage, read> base_opacities_ro: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn cs_age_fade_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= fade_u.splat_count) {
        return;
    }
    var s = splats_rw[idx];
    let max_age = max_ages_ro[idx];
    let base_op = base_opacities_ro[idx];
    let age = s.pos_age.w;
    if (max_age <= 0.0 || base_op <= 0.0 || age >= max_age) {
        s.scale_opacity.w = 0.0;
    } else {
        let age_norm = clamp(age / max_age, 0.0, 1.0);
        let fade = max(1.0 - age_norm * age_norm, 0.0);
        s.scale_opacity.w = base_op * fade;
    }
    splats_rw[idx] = s;
}
"#;

const FERNBANK_CAUSAL_COMPOSITE_WGSL: &str = r#"
struct CompositeUniform {
    apply_srgb: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> comp_u: CompositeUniform;
@group(0) @binding(1) var splat_hdr_tex: texture_2d<f32>;

struct CompositeOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) idx: u32) -> CompositeOut {
    let uv = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    return CompositeOut(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0));
}

@fragment
fn fs_composite(in: CompositeOut) -> @location(0) vec4<f32> {
    let dims = textureDimensions(splat_hdr_tex);
    let coord = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let texel = textureLoad(splat_hdr_tex, coord, 0);
    if (texel.a >= 0.9999 && dot(texel.rgb, texel.rgb) < 1e-8) {
        discard;
    }
    let lin = max(texel.rgb, vec3<f32>(0.0));
    let rgb = select(lin, pow(lin, vec3<f32>(1.0 / 2.2)), comp_u.apply_srgb > 0.5);
    return vec4<f32>(rgb, clamp(texel.a, 0.0, 1.0));
}
"#;

const FERNBANK_CAUSAL_FALLBACK_WGSL: &str = r#"
struct FallbackCameraUniform {
    view_proj: mat4x4f,
    eye_srgb: vec4f,
}

@group(0) @binding(0) var<uniform> u: FallbackCameraUniform;

struct VertexIn {
    @location(0) pos_opacity: vec4f,
    @location(1) axis_u_len: vec4f,
    @location(2) color_minor: vec4f,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) local_uv: vec2f,
    @location(1) color: vec3f,
    @location(2) alpha: f32,
}

const QUAD: array<vec2f, 6> = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0,  1.0),
);

fn safe_norm(v: vec3f, fallback: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

@vertex
fn vs(@builtin(vertex_index) vert_idx: u32, inst: VertexIn) -> VertexOut {
    let quad = QUAD[vert_idx % 6u];
    let alpha = clamp(inst.pos_opacity.w, 0.0, 0.95);
    if (alpha <= 0.002) {
        return VertexOut(vec4f(0.0, 0.0, 2.0, 1.0), quad, vec3f(0.0), 0.0);
    }
    let center = inst.pos_opacity.xyz;
    let to_cam = safe_norm(u.eye_srgb.xyz - center, vec3f(0.0, 0.0, 1.0));
    var axis_u = inst.axis_u_len.xyz;
    axis_u = axis_u - to_cam * dot(axis_u, to_cam);
    if (dot(axis_u, axis_u) < 1e-6) {
        let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(to_cam.y) > 0.95);
        axis_u = cross(up_ref, to_cam);
    }
    axis_u = safe_norm(axis_u, vec3f(1.0, 0.0, 0.0));
    let axis_v = safe_norm(cross(to_cam, axis_u), vec3f(0.0, 1.0, 0.0));
    let r_major = max(inst.axis_u_len.w, 0.03);
    let r_minor = max(inst.color_minor.w, 0.03);
    let world_pos = center + axis_u * (quad.x * r_major) + axis_v * (quad.y * r_minor);
    let clip_pos = u.view_proj * vec4f(world_pos, 1.0);
    return VertexOut(clip_pos, quad, max(inst.color_minor.rgb, vec3f(0.0)), alpha);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4f {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) {
        discard;
    }
    let gauss = exp(-r2 * 4.4) * (1.0 - r2);
    let alpha = clamp(in.alpha * gauss, 0.0, 0.92);
    if (alpha < 0.002) {
        discard;
    }
    let rgb = select(pow(in.color, vec3f(1.0 / 2.2)), in.color, u.eye_srgb.w > 0.5);
    return vec4f(rgb, alpha);
}
"#;

#[derive(Debug)]
struct FernbankCausalGpuStorage {
    causal_pipe: CausalGaussianSplatPipeline,
    relight_pipe: RelightableCausalSplatPipeline,
    bgl_depth_to_visbuf: BindGroupLayout,
    pipe_depth_to_visbuf: ComputePipeline,
    bgl_age_fade: BindGroupLayout,
    pipe_age_fade: ComputePipeline,
    bgl_composite: BindGroupLayout,
    pipe_composite: RenderPipeline,
    comp_uniform_buf: Buffer,
    d2v_u: Buffer,
    d2v_bg: Option<BindGroup>,
    d2v_cached_depth_view: Option<TextureView>,
    fade_u: Buffer,
    fade_bg: BindGroup,
    cached_fade_splat_count: u32,
    splat_buf: Buffer,
    anchor_buf: Buffer,
    max_ages_buf: Buffer,
    base_opacities_buf: Buffer,
    gpu_capacity: usize,
    // RelightableCausalSplat48 + ClusterProjectionDelta GPU-resident buffers
    rest_relight_buf: Buffer,
    live_relight_buf: Buffer,
    bindings_buf: Buffer,
    deltas_buf: Buffer,
    cards_buf: Buffer,
    relight_capacity: usize,
    relight_count: u32,
    relight_uniforms: SplatRelightUniforms,
    // Viewport-cached VisBuffer + Rgba16Float HDR splat targets
    cached_size: [u32; 2],
    visbuf_buf: Option<Buffer>,
    causal_hdr_view: Option<TextureView>,
    relight_hdr_view: Option<TextureView>,
    causal_comp_bg: Option<BindGroup>,
    relight_comp_bg: Option<BindGroup>,
    encoded_causal: bool,
    encoded_relight: bool,
}

#[derive(Debug)]
struct FernbankCausalVertexFallback {
    pipeline: RenderPipeline,
    cam_uniform_buf: Buffer,
    bind_group: BindGroup,
    instance_buf: Buffer,
    instance_capacity: usize,
    staged_instances: Vec<FallbackLiveCausalSplat>,
}

#[derive(Debug)]
enum CausalFieldBackend {
    GpuStorage(Box<FernbankCausalGpuStorage>),
    VertexFallback(Box<FernbankCausalVertexFallback>),
}

#[derive(Debug)]
struct FernbankCausalFieldPass {
    color_format: TextureFormat,
    backend: CausalFieldBackend,
    capacity: usize,
    max_capacity: usize,
    cpu_splats: Vec<CausalGaussianSplat>,
    cpu_anchors: Vec<CausalSplatAnchor>,
    cpu_max_ages: Vec<f32>,
    cpu_base_opacities: Vec<f32>,
    expire_times: Vec<f32>,
    pending_spawns: Vec<usize>,
    active_span: usize,
    cursor: usize,
    needs_full_upload: bool,
    field: CausalFieldUniforms,
    shockwave_cursor: usize,
    last_time: Option<f64>,
}

impl FernbankCausalFieldPass {
    #[inline(never)]
    fn new_boxed(
        device: &Device,
        color_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Result<Box<Self>, String> {
        Self::new(device, color_format, depth_format).map(Box::new)
    }

    #[inline(never)]
    fn new(
        device: &Device,
        color_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Result<Self, String> {
        let max_binding = device.limits().max_storage_buffer_binding_size as usize;
        let max_by_limit = (max_binding / std::mem::size_of::<CausalGaussianSplat>())
            .max(INITIAL_FERNBANK_CAUSAL_SPLAT_CAPACITY);
        let max_capacity = max_by_limit.min(MAX_FERNBANK_CAUSAL_SPLAT_CAPACITY);
        let capacity = INITIAL_FERNBANK_CAUSAL_SPLAT_CAPACITY.min(max_capacity);

        let dummy = CausalGaussianSplat::new(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::splat(0.1),
            Quat::IDENTITY,
            [0.5, 0.5, 0.5],
            0.0,
            CausalMaterialKind::Smoke,
            0.8,
            1.5,
            0.0,
        );
        let cpu_splats = vec![dummy; capacity];
        let cpu_anchors = vec![CausalSplatAnchor::free(); capacity];
        let cpu_max_ages = vec![0.0_f32; capacity];
        let cpu_base_opacities = vec![0.0_f32; capacity];
        let expire_times = vec![0.0_f32; capacity];

        let backend = if supports_gpu_causal_splats(device) {
            let guard = device.push_error_scope(ErrorFilter::Validation);
            let causal_pipe = CausalGaussianSplatPipeline::new(device);
            let relight_pipe = RelightableCausalSplatPipeline::new(device);
            let helper_mod = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("Fernbank causal GPU helpers"),
                source: ShaderSource::Wgsl(FERNBANK_CAUSAL_GPU_HELPERS_WGSL.into()),
            });
            let comp_mod = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("Fernbank causal HDR composite"),
                source: ShaderSource::Wgsl(FERNBANK_CAUSAL_COMPOSITE_WGSL.into()),
            });

            let bgl_depth_to_visbuf = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Fernbank depth->visbuf BGL"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Texture {
                            sample_type: TextureSampleType::Depth,
                            view_dimension: TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pipe_depth_to_visbuf = {
                let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                    label: Some("Fernbank depth->visbuf layout"),
                    bind_group_layouts: &[Some(&bgl_depth_to_visbuf)],
                    immediate_size: 0,
                });
                device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some("cs_depth_to_visbuf"),
                    layout: Some(&layout),
                    module: &helper_mod,
                    entry_point: Some("cs_depth_to_visbuf"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

            let bgl_age_fade = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Fernbank causal age fade BGL"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pipe_age_fade = {
                let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                    label: Some("Fernbank causal age fade layout"),
                    bind_group_layouts: &[Some(&bgl_age_fade)],
                    immediate_size: 0,
                });
                device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some("cs_age_fade_splats"),
                    layout: Some(&layout),
                    module: &helper_mod,
                    entry_point: Some("cs_age_fade_splats"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

            let bgl_composite = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Fernbank causal HDR composite BGL"),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        ty: BindingType::Texture {
                            sample_type: TextureSampleType::Float { filterable: false },
                            view_dimension: TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let comp_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Fernbank causal HDR composite layout"),
                bind_group_layouts: &[Some(&bgl_composite)],
                immediate_size: 0,
            });
            let pipe_composite = device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("Fernbank causal HDR composite pipeline"),
                layout: Some(&comp_layout),
                vertex: VertexState {
                    module: &comp_mod,
                    entry_point: Some("vs_composite"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module: &comp_mod,
                    entry_point: Some("fs_composite"),
                    targets: &[Some(ColorTargetState {
                        format: color_format,
                        blend: Some(BlendState {
                            color: BlendComponent {
                                src_factor: BlendFactor::One,
                                dst_factor: BlendFactor::SrcAlpha,
                                operation: BlendOperation::Add,
                            },
                            alpha: BlendComponent {
                                src_factor: BlendFactor::Zero,
                                dst_factor: BlendFactor::One,
                                operation: BlendOperation::Add,
                            },
                        }),
                        write_mask: ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(CompareFunction::Always),
                    stencil: StencilState::default(),
                    bias: DepthBiasState::default(),
                }),
                multisample: MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

            if let Some(err) = pollster::block_on(guard.pop()) {
                return Err(err.to_string());
            }

            let apply_srgb = !color_format.is_srgb() && color_format != TextureFormat::Rgba16Float;
            let comp_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank causal composite uniform"),
                contents: bytemuck::bytes_of(&SplatCompositeUniform {
                    apply_srgb: if apply_srgb { 1.0 } else { 0.0 },
                    _pad0: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
                }),
                usage: BufferUsages::UNIFORM,
            });

            let (splat_buf, anchor_buf, max_ages_buf, base_opacities_buf) =
                Self::alloc_dynamic_gpu_buffers(
                    device,
                    &cpu_splats,
                    &cpu_anchors,
                    &cpu_max_ages,
                    &cpu_base_opacities,
                );
            let d2v_u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank depth->visbuf U"),
                contents: bytemuck::bytes_of(&DepthToVisbufUniform {
                    width: 0,
                    height: 0,
                    _pad0: 0,
                    _pad1: 0,
                }),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            });
            let fade_u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank causal age fade U"),
                contents: bytemuck::bytes_of(&AgeFadeUniform {
                    splat_count: 0,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            });
            let fade_bg = Self::create_age_fade_bg(
                device,
                &bgl_age_fade,
                &fade_u,
                &splat_buf,
                &max_ages_buf,
                &base_opacities_buf,
            );

            let cards = ResponsePalette::curated_default().gpu_cards();
            let rest_relight_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank relight rest splats"),
                contents: bytemuck::bytes_of(&RelightableCausalSplat48::default()),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });
            let live_relight_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank relight live splats"),
                contents: bytemuck::bytes_of(&RelightableCausalSplat48::default()),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            });
            let bindings_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank relight cluster bindings"),
                contents: bytemuck::bytes_of(&CausalClusterBinding16::default()),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });
            let deltas_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank relight cluster deltas"),
                contents: bytemuck::bytes_of(&ClusterProjectionDelta::identity()),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });
            let cards_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank relight response cards"),
                contents: bytemuck::cast_slice(&cards),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });

            CausalFieldBackend::GpuStorage(Box::new(FernbankCausalGpuStorage {
                causal_pipe,
                relight_pipe,
                bgl_depth_to_visbuf,
                pipe_depth_to_visbuf,
                bgl_age_fade,
                pipe_age_fade,
                bgl_composite,
                pipe_composite,
                comp_uniform_buf,
                d2v_u,
                d2v_bg: None,
                d2v_cached_depth_view: None,
                fade_u,
                fade_bg,
                cached_fade_splat_count: 0,
                splat_buf,
                anchor_buf,
                max_ages_buf,
                base_opacities_buf,
                gpu_capacity: capacity,
                rest_relight_buf,
                live_relight_buf,
                bindings_buf,
                deltas_buf,
                cards_buf,
                relight_capacity: 1,
                relight_count: 0,
                relight_uniforms: SplatRelightUniforms::default(),
                cached_size: [0, 0],
                visbuf_buf: None,
                causal_hdr_view: None,
                relight_hdr_view: None,
                causal_comp_bg: None,
                relight_comp_bg: None,
                encoded_causal: false,
                encoded_relight: false,
            }))
        } else {
            let guard = device.push_error_scope(ErrorFilter::Validation);
            let module = device.create_shader_module(ShaderModuleDescriptor {
                label: Some("Fernbank 4D Gaussian causal splats fallback"),
                source: ShaderSource::Wgsl(FERNBANK_CAUSAL_FALLBACK_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Fernbank causal fallback BGL"),
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Fernbank causal fallback layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("Fernbank causal fallback pipeline"),
                layout: Some(&layout),
                vertex: VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[Some(VertexBufferLayout {
                        array_stride: std::mem::size_of::<FallbackLiveCausalSplat>() as u64,
                        step_mode: VertexStepMode::Instance,
                        attributes: &[
                            VertexAttribute {
                                format: VertexFormat::Float32x4,
                                offset: 0,
                                shader_location: 0,
                            },
                            VertexAttribute {
                                format: VertexFormat::Float32x4,
                                offset: 16,
                                shader_location: 1,
                            },
                            VertexAttribute {
                                format: VertexFormat::Float32x4,
                                offset: 32,
                                shader_location: 2,
                            },
                        ],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    targets: &[Some(ColorTargetState {
                        format: color_format,
                        blend: Some(BlendState::ALPHA_BLENDING),
                        write_mask: ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(CompareFunction::Less),
                    stencil: StencilState::default(),
                    bias: DepthBiasState::default(),
                }),
                multisample: MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            if let Some(err) = pollster::block_on(guard.pop()) {
                return Err(err.to_string());
            }
            let cam_uniform_buf = device.create_buffer(&BufferDescriptor {
                label: Some("Fernbank causal fallback cam uniform"),
                size: std::mem::size_of::<FallbackCausalCameraUniform>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("Fernbank causal fallback BG"),
                layout: &bgl,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: cam_uniform_buf.as_entire_binding(),
                }],
            });
            let instance_buf = device.create_buffer(&BufferDescriptor {
                label: Some("Fernbank causal fallback instances"),
                size: (capacity * std::mem::size_of::<FallbackLiveCausalSplat>()) as u64,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            CausalFieldBackend::VertexFallback(Box::new(FernbankCausalVertexFallback {
                pipeline,
                cam_uniform_buf,
                bind_group,
                instance_buf,
                instance_capacity: capacity,
                staged_instances: Vec::with_capacity(capacity),
            }))
        };

        let field = CausalFieldUniforms {
            splat_count: 0,
            fluid_current_vel_level: [0.0, 0.0, 0.0, -100.0],
            ..Default::default()
        };
        Ok(Self {
            color_format,
            backend,
            capacity,
            max_capacity,
            cpu_splats,
            cpu_anchors,
            cpu_max_ages,
            cpu_base_opacities,
            expire_times,
            pending_spawns: Vec::new(),
            active_span: 0,
            cursor: 0,
            needs_full_upload: false,
            field,
            shockwave_cursor: 0,
            last_time: None,
        })
    }

    fn alloc_dynamic_gpu_buffers(
        device: &Device,
        splats: &[CausalGaussianSplat],
        anchors: &[CausalSplatAnchor],
        max_ages: &[f32],
        base_opacities: &[f32],
    ) -> (Buffer, Buffer, Buffer, Buffer) {
        let splat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Fernbank causal splats SSBO"),
            contents: bytemuck::cast_slice(splats),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });
        let anchor_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Fernbank causal anchors SSBO"),
            contents: bytemuck::cast_slice(anchors),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        let max_ages_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Fernbank causal max_ages SSBO"),
            contents: bytemuck::cast_slice(max_ages),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        let base_opacities_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Fernbank causal base_opacities SSBO"),
            contents: bytemuck::cast_slice(base_opacities),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        (splat_buf, anchor_buf, max_ages_buf, base_opacities_buf)
    }

    fn create_age_fade_bg(
        device: &Device,
        layout: &BindGroupLayout,
        fade_u: &Buffer,
        splat_buf: &Buffer,
        max_ages_buf: &Buffer,
        base_opacities_buf: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Fernbank causal age fade BG"),
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: fade_u.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: max_ages_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: base_opacities_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Sort, deduplicate, and coalesce dirty spawn indices into maximal contiguous `[start, end)`
    /// spans so callers never overwrite untouched GPU-advected splats while collapsing per-spawn
    /// `queue.write_buffer` bursts to one write per contiguous run.
    fn coalesce_contiguous_runs(indices: &mut Vec<usize>, mut emit: impl FnMut(usize, usize)) {
        if indices.is_empty() {
            return;
        }
        indices.sort_unstable();
        indices.dedup();
        let mut i = 0;
        while i < indices.len() {
            let start = indices[i];
            let mut end = start;
            i += 1;
            while i < indices.len() && indices[i] == end + 1 {
                end = indices[i];
                i += 1;
            }
            emit(start, end + 1);
        }
    }

    fn grow_cpu_mirror(&mut self, new_capacity: usize) {
        if new_capacity <= self.capacity {
            return;
        }
        let dummy = CausalGaussianSplat::new(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::splat(0.1),
            Quat::IDENTITY,
            [0.5, 0.5, 0.5],
            0.0,
            CausalMaterialKind::Smoke,
            0.8,
            1.5,
            0.0,
        );
        self.cpu_splats.resize(new_capacity, dummy);
        self.cpu_anchors
            .resize(new_capacity, CausalSplatAnchor::free());
        self.cpu_max_ages.resize(new_capacity, 0.0);
        self.cpu_base_opacities.resize(new_capacity, 0.0);
        self.expire_times.resize(new_capacity, 0.0);
        self.capacity = new_capacity;
        self.needs_full_upload = true;
    }

    fn clear(&mut self) {
        self.expire_times.fill(0.0);
        self.cpu_max_ages.fill(0.0);
        self.cpu_base_opacities.fill(0.0);
        self.pending_spawns.clear();
        self.active_span = 0;
        self.cursor = 0;
        self.needs_full_upload = true;
        self.field.splat_count = 0;
        self.field.shockwave_count = 0;
        self.field.shockwaves = [CausalShockwave::default(); MAX_CAUSAL_SHOCKWAVES];
        self.shockwave_cursor = 0;
        self.last_time = None;
        if let CausalFieldBackend::GpuStorage(gpu) = &mut self.backend {
            gpu.relight_count = 0;
            gpu.encoded_causal = false;
            gpu.encoded_relight = false;
            gpu.d2v_bg = None;
            gpu.d2v_cached_depth_view = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        &mut self,
        pos: Vec3,
        vel: Vec3,
        scale: Vec3,
        color_rgb: [f32; 3],
        opacity: f32,
        material: CausalMaterialKind,
        compliance: f32,
        damping: f32,
        max_age_s: f32,
    ) {
        if !pos.is_finite() || !vel.is_finite() || !scale.is_finite() {
            return;
        }
        let idx = if self.expire_times[self.cursor] > self.field.time
            && self.capacity < self.max_capacity
        {
            let old_cap = self.capacity;
            let new_cap = (old_cap * 2).min(self.max_capacity);
            self.grow_cpu_mirror(new_cap);
            self.cursor = (old_cap + 1) % self.capacity;
            old_cap
        } else {
            let idx = self.cursor;
            self.cursor = (self.cursor + 1) % self.capacity;
            idx
        };
        let op = opacity.clamp(0.02, 0.95);
        let max_age = max_age_s.clamp(0.08, 12.0);
        self.cpu_splats[idx] = CausalGaussianSplat::new(
            pos,
            vel,
            scale.max(Vec3::splat(0.05)),
            Quat::IDENTITY,
            color_rgb,
            op,
            material,
            compliance,
            damping,
            0.0,
        );
        self.cpu_anchors[idx] = CausalSplatAnchor::free();
        self.cpu_max_ages[idx] = max_age;
        self.cpu_base_opacities[idx] = op;
        self.expire_times[idx] = self.field.time + max_age;
        self.active_span = self.active_span.max(idx + 1).min(self.capacity);
        self.pending_spawns.push(idx);
    }

    #[allow(clippy::too_many_arguments)]
    fn set_relightable_clusters(
        &mut self,
        device: &Device,
        queue: &Queue,
        splats: &[RelightableCausalSplat48],
        bindings: &[CausalClusterBinding16],
        deltas: &[ClusterProjectionDelta],
        cards: &[ResponseCardGpu128],
        relight_uniforms: SplatRelightUniforms,
    ) {
        let CausalFieldBackend::GpuStorage(gpu) = &mut self.backend else {
            return;
        };
        if splats.is_empty() {
            gpu.relight_count = 0;
            return;
        }
        let n = splats.len().min(self.max_capacity);
        if n > gpu.relight_capacity {
            let new_cap = n.next_power_of_two().min(self.max_capacity);
            gpu.rest_relight_buf = device.create_buffer(&BufferDescriptor {
                label: Some("Fernbank relight rest splats"),
                size: (new_cap * std::mem::size_of::<RelightableCausalSplat48>()) as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.live_relight_buf = device.create_buffer(&BufferDescriptor {
                label: Some("Fernbank relight live splats"),
                size: (new_cap * std::mem::size_of::<RelightableCausalSplat48>()) as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            gpu.relight_capacity = new_cap;
        }
        queue.write_buffer(&gpu.rest_relight_buf, 0, bytemuck::cast_slice(&splats[..n]));
        queue.write_buffer(&gpu.live_relight_buf, 0, bytemuck::cast_slice(&splats[..n]));

        let safe_bindings = if bindings.is_empty() {
            vec![CausalClusterBinding16::default()]
        } else {
            bindings.to_vec()
        };
        if (std::mem::size_of_val(safe_bindings.as_slice()) as u64) > gpu.bindings_buf.size() {
            gpu.bindings_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank relight cluster bindings"),
                contents: bytemuck::cast_slice(&safe_bindings),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });
        } else {
            queue.write_buffer(&gpu.bindings_buf, 0, bytemuck::cast_slice(&safe_bindings));
        }

        let safe_deltas = if deltas.is_empty() {
            vec![ClusterProjectionDelta::identity()]
        } else {
            deltas.to_vec()
        };
        if (std::mem::size_of_val(safe_deltas.as_slice()) as u64) > gpu.deltas_buf.size() {
            gpu.deltas_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fernbank relight cluster deltas"),
                contents: bytemuck::cast_slice(&safe_deltas),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            });
        } else {
            queue.write_buffer(&gpu.deltas_buf, 0, bytemuck::cast_slice(&safe_deltas));
        }

        if !cards.is_empty() {
            if (std::mem::size_of_val(cards) as u64) > gpu.cards_buf.size() {
                gpu.cards_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Fernbank relight response cards"),
                    contents: bytemuck::cast_slice(cards),
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                });
            } else {
                queue.write_buffer(&gpu.cards_buf, 0, bytemuck::cast_slice(cards));
            }
        }
        gpu.relight_count = n as u32;
        gpu.relight_uniforms = relight_uniforms;
    }

    fn update_cluster_deltas(
        &mut self,
        queue: &Queue,
        deltas: &[ClusterProjectionDelta],
        relight_uniforms: SplatRelightUniforms,
    ) {
        let CausalFieldBackend::GpuStorage(gpu) = &mut self.backend else {
            return;
        };
        if !deltas.is_empty() && (std::mem::size_of_val(deltas) as u64) <= gpu.deltas_buf.size() {
            queue.write_buffer(&gpu.deltas_buf, 0, bytemuck::cast_slice(deltas));
        }
        gpu.relight_uniforms = relight_uniforms;
    }

    fn trigger_shockwave(
        &mut self,
        center: Vec3,
        base_radius: f32,
        impulse_strength: f32,
        shell_width: f32,
        wave_speed: f32,
    ) {
        if !center.is_finite() || !impulse_strength.is_finite() {
            return;
        }
        let slot = self.shockwave_cursor;
        self.shockwave_cursor = (self.shockwave_cursor + 1) % MAX_CAUSAL_SHOCKWAVES;
        self.field.shockwaves[slot] = CausalShockwave::new(
            center,
            base_radius.max(0.25),
            impulse_strength.clamp(1.0, 80.0),
            shell_width.max(0.5),
            wave_speed.max(2.0),
            0.0,
        );
        self.field.shockwave_count =
            (self.field.shockwave_count + 1).min(MAX_CAUSAL_SHOCKWAVES as u32);
    }

    fn update_field(&mut self, vortex_center: Vec3, vortex_omega: f32, wind_dir: Vec3) {
        if vortex_center.is_finite() {
            self.field.wind_vortex_center_omega = [
                vortex_center.x,
                vortex_center.y,
                vortex_center.z,
                vortex_omega.clamp(-24.0, 24.0),
            ];
        }
        if wind_dir.is_finite() {
            self.field.wind_dir_gust = [wind_dir.x, wind_dir.y, wind_dir.z, 0.45];
        }
    }

    fn advance_field_clock(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped_dt = dt.clamp(1.0 / 240.0, 0.05);
        self.field.dt = clamped_dt;
        self.field.time += clamped_dt;
        let sw_n = (self.field.shockwave_count as usize).min(MAX_CAUSAL_SHOCKWAVES);
        for sw in &mut self.field.shockwaves[..sw_n] {
            sw.impulse_falloff_speed_time[3] += clamped_dt;
            if sw.impulse_falloff_speed_time[3] > 1.25 {
                sw.impulse_falloff_speed_time[0] = 0.0;
            }
        }
        if let CausalFieldBackend::VertexFallback(_) = &self.backend
            && self.active_span > 0
        {
            let span = self.active_span;
            self.field.splat_count = span as u32;
            foreplay_render::gaussian_causal_splats::advect_causal_splats_cpu(
                &mut self.cpu_splats[..span],
                &self.cpu_anchors[..span],
                &self.field,
            );
            for i in 0..span {
                if self.expire_times[i] > 0.0
                    && (!self.cpu_splats[i].age().is_finite()
                        || self.cpu_splats[i].age() >= self.cpu_max_ages[i])
                {
                    self.expire_times[i] = 0.0;
                }
            }
        }
    }

    #[cfg(test)]
    fn active_count(&self) -> usize {
        self.expire_times[..self.active_span]
            .iter()
            .filter(|&&t| t > self.field.time)
            .count()
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_gpu(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        depth_view: &TextureView,
        size: [u32; 2],
        camera: &PerspectiveCamera3D,
        time: f64,
    ) {
        let dt = self
            .last_time
            .map_or(0.0, |prev| (time - prev).clamp(0.0, 0.05) as f32);
        self.last_time = Some(time);
        self.advance_field_clock(dt);

        let CausalFieldBackend::GpuStorage(gpu) = &mut self.backend else {
            return;
        };
        gpu.encoded_causal = false;
        gpu.encoded_relight = false;

        let active_span = self.active_span;
        let has_dynamic = self.expire_times[..active_span]
            .iter()
            .any(|&t| t > self.field.time);
        let has_relight = gpu.relight_count > 0;
        if !has_dynamic && !has_relight {
            return;
        }

        if self.needs_full_upload || gpu.gpu_capacity < self.capacity {
            if gpu.gpu_capacity < self.capacity {
                let (sb, ab, mab, bob) = Self::alloc_dynamic_gpu_buffers(
                    device,
                    &self.cpu_splats,
                    &self.cpu_anchors,
                    &self.cpu_max_ages,
                    &self.cpu_base_opacities,
                );
                gpu.splat_buf = sb;
                gpu.anchor_buf = ab;
                gpu.max_ages_buf = mab;
                gpu.base_opacities_buf = bob;
                gpu.fade_bg = Self::create_age_fade_bg(
                    device,
                    &gpu.bgl_age_fade,
                    &gpu.fade_u,
                    &gpu.splat_buf,
                    &gpu.max_ages_buf,
                    &gpu.base_opacities_buf,
                );
                gpu.gpu_capacity = self.capacity;
            } else {
                queue.write_buffer(&gpu.splat_buf, 0, bytemuck::cast_slice(&self.cpu_splats));
                queue.write_buffer(&gpu.anchor_buf, 0, bytemuck::cast_slice(&self.cpu_anchors));
                queue.write_buffer(
                    &gpu.max_ages_buf,
                    0,
                    bytemuck::cast_slice(&self.cpu_max_ages),
                );
                queue.write_buffer(
                    &gpu.base_opacities_buf,
                    0,
                    bytemuck::cast_slice(&self.cpu_base_opacities),
                );
            }
            self.needs_full_upload = false;
            self.pending_spawns.clear();
        } else if !self.pending_spawns.is_empty() {
            if self.pending_spawns.len() > 256 {
                let n = self.active_span;
                queue.write_buffer(
                    &gpu.splat_buf,
                    0,
                    bytemuck::cast_slice(&self.cpu_splats[..n]),
                );
                queue.write_buffer(
                    &gpu.anchor_buf,
                    0,
                    bytemuck::cast_slice(&self.cpu_anchors[..n]),
                );
                queue.write_buffer(
                    &gpu.max_ages_buf,
                    0,
                    bytemuck::cast_slice(&self.cpu_max_ages[..n]),
                );
                queue.write_buffer(
                    &gpu.base_opacities_buf,
                    0,
                    bytemuck::cast_slice(&self.cpu_base_opacities[..n]),
                );
            } else {
                // Coalesce contiguous spawn runs (typically 1 run for ring-cursor spawns, 2 on
                // wrap-around) instead of 4x queue.write_buffer per spawn (up to 1,024/frame).
                Self::coalesce_contiguous_runs(&mut self.pending_spawns, |start, end| {
                    let s_off = (start * std::mem::size_of::<CausalGaussianSplat>()) as u64;
                    let a_off = (start * std::mem::size_of::<CausalSplatAnchor>()) as u64;
                    let f_off = (start * std::mem::size_of::<f32>()) as u64;
                    queue.write_buffer(
                        &gpu.splat_buf,
                        s_off,
                        bytemuck::cast_slice(&self.cpu_splats[start..end]),
                    );
                    queue.write_buffer(
                        &gpu.anchor_buf,
                        a_off,
                        bytemuck::cast_slice(&self.cpu_anchors[start..end]),
                    );
                    queue.write_buffer(
                        &gpu.max_ages_buf,
                        f_off,
                        bytemuck::cast_slice(&self.cpu_max_ages[start..end]),
                    );
                    queue.write_buffer(
                        &gpu.base_opacities_buf,
                        f_off,
                        bytemuck::cast_slice(&self.cpu_base_opacities[start..end]),
                    );
                });
            }
            self.pending_spawns.clear();
        }

        let w = size[0].max(1);
        let h = size[1].max(1);
        if gpu.cached_size != [w, h] {
            let vis_bytes = u64::from(w) * u64::from(h) * 8;
            gpu.visbuf_buf = Some(device.create_buffer(&BufferDescriptor {
                label: Some("Fernbank causal visbuf"),
                size: vis_bytes.max(16),
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            let mk_hdr = |label: &str| {
                device
                    .create_texture(&TextureDescriptor {
                        label: Some(label),
                        size: Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: TextureFormat::Rgba16Float,
                        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            let causal_v = mk_hdr("Fernbank causal splats Rgba16Float");
            let relight_v = mk_hdr("Fernbank relight splats Rgba16Float");
            let mk_comp_bg = |label: &str, view: &TextureView| {
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some(label),
                    layout: &gpu.bgl_composite,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: gpu.comp_uniform_buf.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::TextureView(view),
                        },
                    ],
                })
            };
            gpu.causal_comp_bg = Some(mk_comp_bg("Fernbank causal comp BG", &causal_v));
            gpu.relight_comp_bg = Some(mk_comp_bg("Fernbank relight comp BG", &relight_v));
            gpu.causal_hdr_view = Some(causal_v);
            gpu.relight_hdr_view = Some(relight_v);
            gpu.d2v_bg = None;
            gpu.d2v_cached_depth_view = None;
            queue.write_buffer(
                &gpu.d2v_u,
                0,
                bytemuck::bytes_of(&DepthToVisbufUniform {
                    width: w,
                    height: h,
                    _pad0: 0,
                    _pad1: 0,
                }),
            );
            gpu.cached_size = [w, h];
        }

        let visbuf_buf = gpu.visbuf_buf.as_ref().expect("visbuf allocated");

        // 1. Convert Depth32Float -> VisPixel64 GPU buffer for per-pixel splat occlusion.
        if gpu.d2v_bg.is_none() || gpu.d2v_cached_depth_view.as_ref() != Some(depth_view) {
            gpu.d2v_bg = Some(device.create_bind_group(&BindGroupDescriptor {
                label: Some("Fernbank depth->visbuf BG"),
                layout: &gpu.bgl_depth_to_visbuf,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: gpu.d2v_u.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(depth_view),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: visbuf_buf.as_entire_binding(),
                    },
                ],
            }));
            gpu.d2v_cached_depth_view = Some(depth_view.clone());
        }
        let d2v_bg = gpu.d2v_bg.as_ref().expect("d2v bind group cached");
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Fernbank depth->visbuf"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&gpu.pipe_depth_to_visbuf);
            cpass.set_bind_group(0, d2v_bg, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }

        // 2. Dynamic 4D CausalGaussianSplatPipeline (GPU age-fade -> advect -> EWA project -> 4-pass LSD radix sort -> VisBuf raster).
        if has_dynamic {
            let splat_count = active_span as u32;
            if splat_count != gpu.cached_fade_splat_count {
                queue.write_buffer(
                    &gpu.fade_u,
                    0,
                    bytemuck::bytes_of(&AgeFadeUniform {
                        splat_count,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                );
                gpu.cached_fade_splat_count = splat_count;
            }
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("Fernbank causal age fade"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&gpu.pipe_age_fade);
                cpass.set_bind_group(0, &gpu.fade_bg, &[]);
                cpass.dispatch_workgroups(splat_count.div_ceil(64), 1, 1);
            }

            self.field.splat_count = splat_count;
            let causal_hdr = gpu.causal_hdr_view.as_ref().expect("causal hdr view");
            if gpu
                .causal_pipe
                .encode_frame_zero_readback(
                    device,
                    encoder,
                    &gpu.splat_buf,
                    &gpu.anchor_buf,
                    &self.field,
                    camera,
                    w,
                    h,
                    Some(visbuf_buf),
                    causal_hdr,
                )
                .is_ok()
            {
                gpu.encoded_causal = true;
            }
        }

        // 3. RelightableCausalSplatPipeline (RelightableCausalSplat48 KHR_spz + ClusterProjectionDelta + 4-pass LSD radix sort).
        if has_relight {
            let relight_hdr = gpu.relight_hdr_view.as_ref().expect("relight hdr view");
            let _ = gpu.relight_pipe.encode_frame_zero_readback(
                device,
                encoder,
                &gpu.rest_relight_buf,
                &gpu.live_relight_buf,
                &gpu.bindings_buf,
                &gpu.deltas_buf,
                &gpu.cards_buf,
                &gpu.relight_uniforms,
                camera,
                w,
                h,
                gpu.relight_count,
                Some(visbuf_buf),
                relight_hdr,
                None,
            );
            gpu.encoded_relight = true;
        }
    }

    fn draw_composite(
        &mut self,
        device: &Device,
        queue: &Queue,
        pass: &mut RenderPass<'_>,
        view_proj: Mat4,
        eye: Vec3,
    ) {
        match &mut self.backend {
            CausalFieldBackend::GpuStorage(gpu) => {
                if gpu.encoded_relight
                    && let Some(bg) = &gpu.relight_comp_bg
                {
                    pass.set_pipeline(&gpu.pipe_composite);
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(0..3, 0..1);
                }
                if gpu.encoded_causal
                    && let Some(bg) = &gpu.causal_comp_bg
                {
                    pass.set_pipeline(&gpu.pipe_composite);
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            CausalFieldBackend::VertexFallback(fb) => {
                fb.staged_instances.clear();
                for i in 0..self.active_span {
                    if self.expire_times[i] <= 0.0 {
                        continue;
                    }
                    let sp = &self.cpu_splats[i];
                    let age_norm = (sp.age() / self.cpu_max_ages[i].max(1e-3)).clamp(0.0, 1.0);
                    let fade = (1.0 - age_norm * age_norm).max(0.0);
                    let grow = 1.0 + age_norm * 1.45;
                    let op = self.cpu_base_opacities[i] * fade;
                    if op < 0.005 {
                        continue;
                    }
                    let p = sp.position();
                    let v = sp.velocity();
                    let s = sp.scale();
                    let col = sp.color_rgb();
                    let axis_u = if v.length_squared() > 0.04 {
                        v.normalize()
                    } else {
                        sp.rotation() * Vec3::X
                    };
                    let major = (s.x.max(s.y).max(s.z) * grow).clamp(0.06, 2.8);
                    let minor = (s.y.min(s.z) * (1.0 + age_norm * 1.1)).clamp(0.05, 2.2);
                    fb.staged_instances.push(FallbackLiveCausalSplat {
                        pos_opacity: [p.x, p.y, p.z, op],
                        axis_u_len: [axis_u.x, axis_u.y, axis_u.z, major],
                        color_minor: [col[0], col[1], col[2], minor],
                    });
                }
                if fb.staged_instances.is_empty() {
                    return;
                }
                if fb.staged_instances.len() > fb.instance_capacity {
                    let new_cap = fb.staged_instances.len().next_power_of_two();
                    fb.instance_buf = device.create_buffer(&BufferDescriptor {
                        label: Some("Fernbank causal fallback instances"),
                        size: (new_cap * std::mem::size_of::<FallbackLiveCausalSplat>()) as u64,
                        usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    fb.instance_capacity = new_cap;
                }
                let cam_u = FallbackCausalCameraUniform {
                    view_proj: view_proj.to_cols_array_2d(),
                    eye_srgb: [
                        eye.x,
                        eye.y,
                        eye.z,
                        if !self.color_format.is_srgb() {
                            1.0
                        } else {
                            0.0
                        },
                    ],
                };
                queue.write_buffer(&fb.cam_uniform_buf, 0, bytemuck::bytes_of(&cam_u));
                queue.write_buffer(
                    &fb.instance_buf,
                    0,
                    bytemuck::cast_slice(&fb.staged_instances),
                );
                pass.set_pipeline(&fb.pipeline);
                pass.set_bind_group(0, &fb.bind_group, &[]);
                pass.set_vertex_buffer(0, fb.instance_buf.slice(..));
                pass.draw(0..6, 0..fb.staged_instances.len() as u32);
            }
        }
    }
}

pub(crate) struct Renderer {
    pub(crate) bank: precache::Bank,
    features: precache::Features,
    pub(crate) save_preview: Option<Texture>,
    pub(crate) lens: Option<Lens>,
    // Thin placards have no camera collision. Keep nearby ones from
    // obscuring the subject when the camera crosses a board.
    placards: Vec<(usize, Mat4)>,
    surface: HyperGeometry,
    outliner: Option<crate::hyper_geometry::outliner::Outliner>,
    gallery_icon: Option<TextureView>,
    rail: Option<cable::Rail>,
    land: Land,
    grove: Option<flora::Grove>,
    cover_archive: std::path::PathBuf,
    format: TextureFormat,
    profile: AssetProfile,
    grade: Option<FernbankGradePass>,
    grade_target: Option<([u32; 2], TextureView)>,
    vfx: Option<FernbankVfxPass>,
    causal_field: Option<Box<FernbankCausalFieldPass>>,
    fluid_particles: Option<Box<foreplay_render::fluid_particles_gpu::FluidParticlesGpu>>,
    fluid_last_time: Option<f64>,
    fernbank_mist_accum: f32,
    world_props: Option<Box<FernbankWorldPropsPass>>,
    world_population: Option<Box<FernbankWorldPopulation>>,
    fernbank_static_cooked_instances: Vec<(CookedMeshId, Mat4, Option<[f32; 3]>)>,
    fernbank_dynamic_props: Vec<PlacedCookedProp>,
    fernbank_extra_cooked_meshes: Option<std::sync::Arc<ExtraCookedMeshMap>>,
    fernbank_zone_beacons: Vec<([f32; 2], f32, [f32; 3])>,
    fernbank_waterfall_layers: Vec<WaterfallLayerStaging>,
    fernbank_flood_surge: f32,
    fernbank_zone_name: &'static str,
    fernbank_mode_pill: Option<String>,
    fernbank_camera_override: Option<(Vec3, Vec3, f32)>,
    vfx_last_time: Option<f64>,
    vfx_last_buttons: u32,
    fernbank_enemies: crate::fernbank_enemies::FernbankEnemyOverlay,
    fernbank_enemy_snapshots: Vec<crate::fernbank_enemies::EnemyVisualSnapshot>,
    fernbank_enemy_actor: Option<HyperActor>,
    fernbank_enemy_instances: Vec<crate::hyper_actor::ActorInstance>,
    fernbank_ocean_transforms: Vec<OceanGpuTransform>,
    fernbank_sky_transforms: Vec<SkyFlockOutput>,
    fernbank_voyager_view: FernbankVoyagerViewState,
    fernbank_cooked_poses: FernbankCookedPoseSnapshot,
    fernbank_show_zone_map: bool,
    fernbank_clicked_zone: Option<usize>,
    fernbank_clicked_quick_warp: Option<crate::fernbank_hud::FernbankQuickWarp>,
    fernbank_ui_events: Vec<egui::Event>,
    fernbank_cursor_pos: Option<egui::Pos2>,
    fernbank_last_scale: f32,
    fernbank_lens_wetness: f32,
    fernbank_camera_offset: Vec3,
    fernbank_driving_occupied: bool,
    demo_props: Option<Box<FernbankWorldPropsPass>>,
    hyper_demo_snapshot: Option<HyperDemoSceneSnapshot>,
    last_clip: Option<(Mat4, Vec3)>,
    smooth_fov: Option<f32>,
    smooth_fov_time: Option<f64>,
    pub(crate) sky: climate::Atmosphere,
    pub(crate) golden: bool,
    pub(crate) actor: HyperActor,
    pub(crate) optics: Optics,
    pub(crate) follow: Option<f32>,
    pub(crate) link: crate::hyper_link::Link,
    signs: Signs,
    wisps: Option<wisp::Wisps>,
    pub(crate) residents: Residents,
    pub(crate) ui: egui::Context,
    hud: egui_wgpu::Renderer,
}
pub(crate) fn scale([x, y]: [u32; 2]) -> f32 {
    (x as f32 / 1280.).min(y as f32 / 720.).clamp(0.34, 3.)
}

/// Exponentially smooth the horizontal FOV under `AssetProfile::Fernbank` so
/// 3P <-> 1P perspective toggles glide smoothly over ~0.2 s instead of snapping.
fn blend_smooth_fov(current: Option<f32>, target: f32, dt: f32) -> f32 {
    const TAU_SECONDS: f32 = 0.065;
    let Some(cur) = current else {
        return target;
    };
    if !cur.is_finite() || !dt.is_finite() || dt > 0.5 {
        return target;
    }
    if dt <= 0.0 {
        return cur;
    }
    let alpha = 1.0 - (-dt / TAU_SECONDS).exp();
    let next = cur + (target - cur) * alpha;
    if (target - next).abs() < 0.05 {
        target
    } else {
        next
    }
}
/// Compute the world-space muzzle origin and normalized aim direction for a Fernbank 3D combat tracer.
fn fernbank_muzzle_ray(
    eye: Vec3,
    look: Vec3,
    player_pos: Vec3,
    first_person: bool,
) -> (Vec3, Vec3) {
    let forward = (look - eye).try_normalize().unwrap_or(Vec3::NEG_Z);
    let right = forward.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let origin = if first_person {
        eye + forward * 0.55 + right * 0.14 - Vec3::Y * 0.10
    } else {
        player_pos + Vec3::Y * 1.38 + forward * 0.45 + right * 0.22
    };
    (origin, forward)
}
/// Keep the angler, rod tip and float in one shot, including at a strike.
/// The camera never steers the player, and either bank can block a shoulder.
fn angling(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if game.player.first_person || !game.play.walking() {
        return None;
    }
    use foreplay_player::hyper::session::FieldKind;
    let site = game
        .field_sites()
        .find(|s| s.kind == FieldKind::Shore && s.planted)?;
    let float = site
        .position
        .with_y(game.water_surface_at(site.position)? + 0.1)
        - Vec3::Z * 5.5;
    let hands = game.player.position + Vec3::Y * 1.21;
    let dir = (float - hands).with_y(0.).try_normalize()?;
    let side = dir.cross(Vec3::Y);
    let center = hands.lerp(float, 0.38) + Vec3::Y * 0.22;
    let reach = (float - hands).length().clamp(3.3, 9.);
    for bias in [1., -1.] {
        let eye = hands + side * (bias * reach * 0.72) - dir * (reach * 0.43) + Vec3::Y * 1.58;
        if [hands, float].iter().all(|target| {
            (0..18).all(|i| !game.floor.obstructed(eye.lerp(*target, i as f32 / 20.)))
        }) {
            return Some((
                eye,
                center,
                2. * (0.61f32.max(0.34 * ratio)).atan().to_degrees(),
            ));
        }
    }
    None
}
/// Frame both participants on the same side of the eyeline. Recheck both
/// sight lines against the dynamic floor so walls and doors remain solid.
fn conversation(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if game.player.first_person {
        return None;
    }
    let pivot = game.play.speaking_pivot()?;
    let actor = game.player.position;
    let delta = (pivot - actor).with_y(0.);
    if !(0.35..=3.4).contains(&delta.length()) {
        return None;
    }
    let along = delta.normalize();
    let side = along.cross(Vec3::Y);
    let a = actor + Vec3::Y * 1.48;
    let b = pivot + Vec3::Y * 0.58;
    let center = a.lerp(b, 0.53);
    let distance = 1.23 + delta.length() * 0.79;
    for weight in [0.28, -0.29, 0.53] {
        for sign in [1., -1.] {
            let view = (side * sign - along * weight).normalize();
            let eye = center + view * distance + Vec3::Y * 0.16;
            let clear =
                |aim: Vec3| (0..18).all(|i| !game.floor.obstructed(eye.lerp(aim, i as f32 / 20.)));
            if clear(a) && clear(b) {
                let angle = 2. * (0.49f32.max(ratio * 0.265)).atan().to_degrees();
                return Some((eye, center, angle));
            }
        }
    }
    None
}
// Keep the station mouth between the order list and the recipe card.
// The camera may sit on either shoulder. Stop before clipping a nearby wall.
fn hearth_camera(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if game.player.first_person {
        return None;
    }
    let (fire, front, ceramic) = game.focused_hearth()?;
    let delta = (game.player.position - fire).with_y(0.);
    if !(0.2..=4.).contains(&delta.length()) {
        return None;
    }
    let side = front.cross(Vec3::Y);
    let target = fire + Vec3::Y * 0.14;
    let views = if ceramic {
        [
            (1.25, 1.23),
            (-1.25, 1.23),
            (1.55, 0.38),
            (-1.55, 0.38),
            (0., 1.55),
        ]
    } else {
        [
            (0.6, 1.65),
            (-0.65, 1.65),
            (0., 1.55),
            (0.57, 1.),
            (-0.63, 1.),
        ]
    };
    for (sx, back) in views {
        let eye =
            target + front * back + side * sx + Vec3::Y * if ceramic { 0.68 } else { 0.27 * back };
        let dir = (target - eye).normalize();
        let across = dir.cross(Vec3::Y).normalize();
        // Close to the furnace the registered collision box reaches above
        // the tray surface, which remains visible at the top of the real mesh.
        let samples = if ceramic { 13 } else { 18 };
        if !(0..samples).all(|i| {
            let q = eye.lerp(target, i as f32 / 25.);
            (q - game.player.position).with_y(0.).length_squared() > 0.27
                && !game.floor.obstructed(q)
        }) {
            continue;
        }
        let tan = (0.355 * ratio).max(0.56);
        let shift = tan * eye.distance(target);
        let center = target - across * shift * 0.29 + Vec3::Y * 0.045;
        return Some((eye, center, 2. * tan.atan().to_degrees()));
    }
    None
}

// Keep the moving grip, platform edge and both hands in frame, even
// while the follow camera would look directly along the cable.
fn crossing(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if !game.riding() || game.player.first_person {
        return None;
    }
    let [a, b] = game.zipline()?;
    let dir = (b - a).with_y(0.).normalize_or_zero();
    let side = dir.cross(Vec3::Y);
    let focus = game.player.position + Vec3::Y * 1.13;
    for sign in [-1., 1.] {
        let eye = focus + side * sign * 4.0 - dir * 1.42 + Vec3::Y * 0.72;
        if (0..24).all(|i| !game.floor.obstructed(focus.lerp(eye, i as f32 / 23.))) {
            let fov = 2. * (0.40 * ratio).max(0.52).atan().to_degrees();
            return Some((eye, focus + dir * 0.32, fov));
        }
    }
    None
}

impl Renderer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepared_with_overrides(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        archive: &Path,
        root: &Path,
        game: &Campaign,
        golden: bool,
        overrides: &AssetResolver,
    ) -> Result<Self, String> {
        if overrides.profile() == AssetProfile::Hyper {
            return Self::prepared(d, q, format, archive, root, game, golden);
        }
        let mut renderer = Self::new_with_overrides(d, q, format, archive, root, game, overrides)?;
        renderer.prewarm(d, golden)?;
        Ok(renderer)
    }

    pub(crate) fn new(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        archive: &Path,
        root: &Path,
        game: &Campaign,
    ) -> Result<Self, String> {
        Self::new_with_overrides(d, q, format, archive, root, game, &AssetResolver::hyper())
    }

    pub(crate) fn new_with_overrides(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        archive: &Path,
        root: &Path,
        game: &Campaign,
        overrides: &AssetResolver,
    ) -> Result<Self, String> {
        let profile = overrides.profile();
        // Overlap pure CPU/disk Fernbank extra-prop decode with GPU startup (disjoint files).
        let fernbank_props_dir = if profile == AssetProfile::Fernbank {
            discover_fernbank_props_dir(overrides)
        } else {
            None
        };
        struct JoinOnDrop<T>(Option<std::thread::JoinHandle<T>>);
        impl<T> Drop for JoinOnDrop<T> {
            fn drop(&mut self) {
                if let Some(h) = self.0.take() {
                    let _ = h.join();
                }
            }
        }
        let mut extra_meshes_job = JoinOnDrop(fernbank_props_dir.clone().map(|dir| {
            std::thread::spawn(move || load_or_get_extra_cooked_meshes(&dir))
        }));
        let sky = climate::Atmosphere::open(archive)?;
        let meshes = archive.join("scene/meshes");
        let mut draws: Vec<_> = game.placements.iter().map(|p| p.draw()).collect();
        let mut dynamic = game.play.build_assets();
        crate::hyper_geometry::field::gates::mount(game, &mut draws, &mut dynamic);
        crate::hyper_geometry::field::mount(game, &mut dynamic);
        if game.replica_triggers().next().is_some() {
            dynamic.push((1_000_001, Vec::new()));
        }
        dynamic.extend(
            game.play
                .field_tool_meshes()
                .into_iter()
                .map(|asset| (asset, Vec::new())),
        );
        let rail = game
            .zipline()
            .map(|ends| cable::Rail::mount(ends, &mut dynamic));
        let scene_format = if profile == AssetProfile::Fernbank {
            TextureFormat::Rgba16Float
        } else {
            format
        };
        let mut surface =
            HyperGeometry::mounted(d, q, scene_format, SAMPLES, &meshes, &draws, &dynamic)?;
        surface.index_world(game)?;
        if let Some((index, _, _)) = game.water {
            surface.hide(index);
        }
        let mut actor = HyperActor::new(d, q, scene_format, SAMPLES, archive, root)?;
        if profile == AssetProfile::Fernbank {
            actor.prepare_fernbank_curves();
        }
        let fernbank_enemy_actor = if profile == AssetProfile::Fernbank {
            Some(HyperActor::body_with_overrides(
                d,
                q,
                scene_format,
                SAMPLES,
                archive,
                root,
                "2855",
                overrides,
            )?)
        } else {
            None
        };
        let mut optics = Optics::new(d, scene_format)?;
        let (
            grade,
            vfx,
            causal_field,
            fluid_particles,
            world_props,
            world_population,
            fernbank_static_cooked_instances,
            fernbank_extra_cooked_meshes,
            fernbank_zone_beacons,
        ) = if profile == AssetProfile::Fernbank {
            optics.set_fernbank_hdr(true);
            let mut props_pass = Box::new(FernbankWorldPropsPass::new(
                d,
                scene_format,
                TextureFormat::Depth32Float,
            )?);
            let extra_meshes = if let Some(props_dir) = fernbank_props_dir {
                props_pass.load_cooked_props_from_dir(d, &props_dir);
                extra_meshes_job.0.take().and_then(|h| h.join().ok())
            } else {
                None
            };
            let water_y = game.water.map_or(0.0, |(_, h, _)| h);
            let fluid_emitters = fernbank_fluid_particle_emitters(water_y);
            let fluid_cfg = foreplay_render::fluid_particles_gpu::FluidParticlesConfig {
                particle_count: 8_192,
                water_level_y: water_y,
                ..Default::default()
            };
            let mut fluid_gpu = Box::new(
                foreplay_render::fluid_particles_gpu::FluidParticlesGpu::new(
                    d,
                    fluid_cfg,
                    &fluid_emitters,
                ),
            );
            fluid_gpu.init_render_pipeline(d, scene_format, TextureFormat::Depth32Float);
            let terrain_height_at = |x: f32, z: f32| -> f32 {
                game.floor
                    .landscape
                    .as_ref()
                    .and_then(|hf| hf.sample(x, z))
                    .unwrap_or_else(|| default_island_height(x, z))
            };
            let pop = Box::new(FernbankWorldPopulation::generate_with_terrain(
                DEFAULT_POPULATION_SEED,
                water_y,
                |x, z| Some(terrain_height_at(x, z)),
            ));
            let mut static_cooked: Vec<(CookedMeshId, Mat4, Option<[f32; 3]>)> = pop
                .static_props()
                .iter()
                .filter_map(|p| {
                    let cid = cooked_mesh_id_for_prop(p.kind)?;
                    if !props_pass.has_cooked_mesh(cid) {
                        return None;
                    }
                    Some((
                        cid,
                        Mat4::from_cols_array_2d(&p.to_col_major_mat4()),
                        p.tint_rgb,
                    ))
                })
                .collect();
            if props_pass.has_cooked_mesh(CookedMeshId::FluidFluxPalm) {
                append_fernbank_fluid_flux_lagoon_palms(
                    &mut static_cooked,
                    water_y,
                    terrain_height_at,
                );
            }
            let wf_site =
                crate::fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook();
            let beacons: Vec<([f32; 2], f32, [f32; 3])> = FernbankZone::ALL
                .iter()
                .map(|&zone| {
                    let wp = zone.waypoint();
                    let base =
                        game.floor
                            .floor(wp.spawn_pos[0], wp.spawn_pos[2], wp.spawn_pos[1] + 24.0);
                    let wf = wf_site
                        .cliff_floor_height_at(wp.spawn_pos[0], wp.spawn_pos[2])
                        .filter(|&h| h <= wp.spawn_pos[1] + 8.0);
                    let zf = zone_floor_height_at(wp.spawn_pos);
                    let mut y = wp.spawn_pos[1];
                    if base.is_finite() {
                        y = y.max(base);
                    }
                    if let Some(h) = wf {
                        y = y.max(h);
                    }
                    if let Some(h) = zf {
                        y = y.max(h);
                    }
                    (
                        [wp.spawn_pos[0], wp.spawn_pos[2]],
                        y,
                        [wp.accent_rgba[0], wp.accent_rgba[1], wp.accent_rgba[2]],
                    )
                })
                .collect();
            (
                Some(FernbankGradePass::new_hdr(d, scene_format, format)?),
                Some(FernbankVfxPass::new(
                    d,
                    scene_format,
                    TextureFormat::Depth32Float,
                )?),
                Some(FernbankCausalFieldPass::new_boxed(
                    d,
                    scene_format,
                    TextureFormat::Depth32Float,
                )?),
                Some(fluid_gpu),
                Some(props_pass),
                Some(pop),
                static_cooked,
                extra_meshes,
                beacons,
            )
        } else {
            (
                None,
                None,
                None,
                None,
                None,
                None,
                Vec::new(),
                None,
                Vec::new(),
            )
        };
        let residents = Residents::new(
            d,
            q,
            scene_format,
            SAMPLES,
            archive,
            root,
            &game.world.scene,
            overrides,
        )?;
        let signs = Signs::new(d, q, scene_format, SAMPLES, game, profile)?;
        let mut land = Land::new(
            d,
            q,
            scene_format,
            SAMPLES,
            game.floor.landscape.as_ref(),
            game.water.map(|(_, h, r)| (h, r)),
            game.pools(),
            &surface.detail.layout,
        )?;
        if profile == AssetProfile::Fernbank {
            land.enable_coastal_shoaling_waves(true, 0.55, 4.8);
        }
        println!(
            "{}   {} mesh instances   {} absent   {} triangles before culling   {} colliders",
            game.world.scene.name,
            surface.loaded,
            surface.missing,
            surface.triangles,
            game.floor.volumes()
        );
        let ui = egui::Context::default();
        crate::showcase_hud::golden::fonts(&ui);
        let hud = egui_wgpu::Renderer::new(d, format, Default::default());
        Ok(Self {
            lens: None,
            bank: Default::default(),
            features: precache::Features::select(game),
            placards: game
                .placements
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    if p.mesh != 1_000_001
                        || !matches!(p.materials.first(), Some(7117 | 7123 | 7124))
                    {
                        return None;
                    }
                    let m = p.matrix;
                    let size =
                        Vec3::new(m.x_axis.length(), m.y_axis.length(), m.z_axis.length()) * 100.;
                    let narrow = size.x.min(size.y);
                    let inv = m.inverse();
                    let panel = size.z > 0.36 && narrow < 0.22 && p.materials[0] != 7117;
                    let header = size.x.max(size.y) > 3.
                        && size.z <= 0.85
                        && narrow <= 1.25
                        && p.materials[0] != 7123;
                    ((panel || header) && inv.is_finite()).then_some((i, inv))
                })
                .collect(),
            surface,
            outliner: None,
            gallery_icon: crate::hyper_geometry::outliner::Outliner::icon(
                d,
                q,
                archive,
                game,
                scene_format,
            )?,
            rail,
            sky,
            grove: None,
            cover_archive: archive.to_owned(),
            save_preview: None,
            format: scene_format,
            profile,
            grade,
            grade_target: None,
            vfx,
            causal_field,
            fluid_particles,
            fluid_last_time: None,
            fernbank_mist_accum: 0.0,
            world_props,
            world_population,
            fernbank_static_cooked_instances,
            fernbank_dynamic_props: Vec::new(),
            fernbank_extra_cooked_meshes,
            fernbank_zone_beacons,
            fernbank_waterfall_layers: Vec::new(),
            fernbank_flood_surge: 0.0,
            fernbank_zone_name: "COASTAL BAY",
            fernbank_mode_pill: None,
            fernbank_camera_override: None,
            vfx_last_time: None,
            vfx_last_buttons: 0,
            fernbank_enemies: {
                let mut overlay = crate::fernbank_enemies::FernbankEnemyOverlay::new();
                overlay.use_3d_meshes = profile == AssetProfile::Fernbank;
                overlay
            },
            fernbank_enemy_snapshots: Vec::new(),
            fernbank_enemy_actor,
            fernbank_enemy_instances: Vec::new(),
            fernbank_ocean_transforms: Vec::new(),
            fernbank_sky_transforms: Vec::new(),
            fernbank_voyager_view: FernbankVoyagerViewState::default(),
            fernbank_cooked_poses: FernbankCookedPoseSnapshot::default(),
            fernbank_show_zone_map: false,
            fernbank_clicked_zone: None,
            fernbank_clicked_quick_warp: None,
            fernbank_ui_events: Vec::new(),
            fernbank_cursor_pos: None,
            fernbank_last_scale: 1.0,
            fernbank_lens_wetness: 0.0,
            fernbank_camera_offset: Vec3::ZERO,
            fernbank_driving_occupied: false,
            demo_props: None,
            hyper_demo_snapshot: None,
            last_clip: None,
            smooth_fov: None,
            smooth_fov_time: None,
            golden: false,
            land,
            actor,
            ui,
            hud,
            optics,
            follow: None,
            link: crate::hyper_link::Link::new(scene_format, SAMPLES, archive, root),
            signs,
            wisps: game
                .play
                .wayfarer()
                .is_some()
                .then(|| wisp::Wisps::new(d, scene_format)),
            residents,
        })
    }
    /// User interface textures live as long as the player view, across
    /// render worlds. Keep egui's ID allocator and its GPU bindings together.
    pub(crate) fn swap_interface(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.ui, &mut other.ui);
        std::mem::swap(&mut self.hud, &mut other.hud);
    }
    pub(crate) fn reset_residents(&mut self) {
        self.residents.reset();
        self.link.ping_clear();
        self.sky.reset();
        self.smooth_fov = None;
        self.smooth_fov_time = None;
        self.vfx_last_time = None;
        self.vfx_last_buttons = 0;
        self.fluid_last_time = None;
        self.fernbank_mist_accum = 0.0;
        self.fernbank_enemies.reset();
        self.fernbank_enemy_snapshots.clear();
        self.fernbank_ocean_transforms.clear();
        self.fernbank_sky_transforms.clear();
        self.fernbank_voyager_view = FernbankVoyagerViewState::default();
        self.fernbank_show_zone_map = false;
        self.fernbank_clicked_zone = None;
        self.fernbank_clicked_quick_warp = None;
        self.fernbank_ui_events.clear();
        self.fernbank_lens_wetness = 0.0;
        self.fernbank_camera_offset = Vec3::ZERO;
        self.fernbank_driving_occupied = false;
        self.fernbank_camera_override = None;
        self.fernbank_mode_pill = None;
        self.fernbank_waterfall_layers.clear();
        self.fernbank_flood_surge = 0.0;
        self.hyper_demo_snapshot = None;
        if let Some(props) = &mut self.demo_props {
            props.clear();
        }
        self.last_clip = None;
        if let Some(vfx) = &mut self.vfx {
            vfx.clear_tracers();
        }
        if let Some(cf) = &mut self.causal_field {
            cf.clear();
        }
        if let Some(props) = &mut self.world_props {
            props.clear();
        }
    }
    pub(crate) fn set_fernbank_hud_context(
        &mut self,
        zone_name: &'static str,
        mode_pill: Option<String>,
        camera_override: Option<(Vec3, Vec3, f32)>,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_zone_name = zone_name;
            self.fernbank_mode_pill = mode_pill;
            self.fernbank_camera_override = camera_override;
        }
    }
    pub(crate) fn set_fernbank_ecosystem(
        &mut self,
        ocean: &[OceanGpuTransform],
        sky: &[SkyFlockOutput],
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_ocean_transforms.clear();
            self.fernbank_ocean_transforms.extend_from_slice(ocean);
            self.fernbank_sky_transforms.clear();
            self.fernbank_sky_transforms.extend_from_slice(sky);
        }
    }
    pub(crate) fn set_fernbank_voyager_view(
        &mut self,
        view: FernbankVoyagerViewState,
        show_zone_map: bool,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_voyager_view = view;
            self.fernbank_show_zone_map = show_zone_map;
        }
    }
    pub(crate) fn push_fernbank_cursor(&mut self, xy: [f32; 2], _size: [u32; 2]) {
        if self.profile == AssetProfile::Fernbank && self.fernbank_show_zone_map {
            let s = self.fernbank_last_scale.max(0.1);
            let pos = egui::pos2(xy[0] / s, xy[1] / s);
            self.fernbank_cursor_pos = Some(pos);
            self.fernbank_ui_events.push(egui::Event::PointerMoved(pos));
        }
    }
    pub(crate) fn push_fernbank_click(&mut self, right: bool, down: bool) {
        if self.profile == AssetProfile::Fernbank && self.fernbank_show_zone_map && !right {
            let pos = self.fernbank_cursor_pos.unwrap_or(egui::Pos2::ZERO);
            self.fernbank_ui_events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: down,
                modifiers: egui::Modifiers::NONE,
            });
        }
    }
    pub(crate) fn take_fernbank_clicked_zone(&mut self) -> Option<usize> {
        self.fernbank_clicked_zone.take()
    }
    pub(crate) fn take_fernbank_clicked_quick_warp(
        &mut self,
    ) -> Option<crate::fernbank_hud::FernbankQuickWarp> {
        self.fernbank_clicked_quick_warp.take()
    }
    pub(crate) fn set_fernbank_cooked_poses(&mut self, poses: FernbankCookedPoseSnapshot) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_cooked_poses = poses;
        }
    }
    pub(crate) fn inject_fernbank_player_wake(
        &mut self,
        world_xz: [f32; 2],
        radius_m: f32,
        velocity_xz: [f32; 2],
        splash_strength: f32,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.land
                .inject_player_wake(world_xz, radius_m, velocity_xz, splash_strength);
        }
    }
    pub(crate) fn inject_fernbank_waterfall_plunge(
        &mut self,
        plunge_xz: [f32; 2],
        cliff_lip_xz: [f32; 2],
        discharge_m3_s: f32,
        flood_surge: f32,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.land
                .inject_waterfall_plunge(plunge_xz, cliff_lip_xz, discharge_m3_s, flood_surge);
        }
    }
    pub(crate) fn clear_fernbank_world_props(&mut self) {
        self.fernbank_waterfall_layers.clear();
        self.fernbank_camera_override = None;
        self.fernbank_mode_pill = None;
        self.fernbank_driving_occupied = false;
        self.fernbank_ocean_transforms.clear();
        self.fernbank_sky_transforms.clear();
        self.fernbank_voyager_view = FernbankVoyagerViewState::default();
        if let Some(cf) = &mut self.causal_field {
            cf.clear();
        }
        if let Some(props) = &mut self.world_props {
            props.clear();
        }
    }
    pub(crate) fn set_fernbank_driving_occupied(&mut self, occupied: bool) {
        self.fernbank_driving_occupied = self.profile == AssetProfile::Fernbank && occupied;
    }
    pub(crate) fn fernbank_world_population(&self) -> Option<&FernbankWorldPopulation> {
        self.world_population.as_deref()
    }
    pub(crate) fn set_hyper_demo_scene(
        &mut self,
        d: &Device,
        deer: &[crate::hyper_actor::DemoDeerPose],
        scene: Option<HyperDemoSceneSnapshot>,
    ) -> Result<(), String> {
        if self.profile != AssetProfile::Hyper {
            self.hyper_demo_snapshot = None;
            self.residents.set_demo_deer(&[]);
            return Ok(());
        }
        self.residents.set_demo_deer(deer);
        if scene.is_some() && self.demo_props.is_none() {
            self.demo_props = Some(create_demo_props_pass(d, self.format)?);
        }
        self.hyper_demo_snapshot = scene;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_fernbank_world_props(
        &mut self,
        waterfall: &crate::fernbank_waterfall::WaterfallCascadeMesh,
        flood_surge: f32,
        vehicle_data: &crate::fernbank_vehicles::LiveVehicleRenderData,
        voyager_boxes: &[crate::fernbank_zones::ArenaPropBox],
        sports_meshes: &[crate::fernbank_sports::SportPropMesh],
        time_s: f32,
    ) {
        if self.profile != AssetProfile::Fernbank {
            return;
        }
        let Some(props) = &mut self.world_props else {
            return;
        };
        props.clear();
        self.fernbank_flood_surge = if flood_surge.is_finite() {
            flood_surge.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let push_vehicle_indexed = |props: &mut FernbankWorldPropsPass,
                                    verts: &[crate::fernbank_vehicles::VehicleRenderVertex],
                                    indices: &[u32],
                                    mat_kind: f32| {
            for tri in indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                    continue;
                }
                let mk = |v: &crate::fernbank_vehicles::VehicleRenderVertex| {
                    PropVertex::new(
                        Vec3::from_array(v.position),
                        Vec3::from_array(v.normal),
                        [v.position[0] * 0.25, v.position[2] * 0.25],
                        [v.color[0], v.color[1], v.color[2]],
                        v.roughness,
                        v.metallic,
                        0.0,
                        mat_kind,
                        v.color[3],
                    )
                };
                props.push_opaque_triangle(mk(&verts[i0]), mk(&verts[i1]), mk(&verts[i2]));
            }
        };

        let push_arena_box =
            |props: &mut FernbankWorldPropsPass, b: &crate::fernbank_zones::ArenaPropBox| {
                use crate::fernbank_zones::ArenaPropKind;
                let mat = match b.kind {
                    ArenaPropKind::RangeFloorPad
                    | ArenaPropKind::CoverWall
                    | ArenaPropKind::BarrierLow => material_kind::CONCRETE,
                    ArenaPropKind::TargetStand
                    | ArenaPropKind::TargetPlate
                    | ArenaPropKind::TargetHeadPlate
                    | ArenaPropKind::ArmoredDrone => material_kind::BRUSHED_STEEL,
                    ArenaPropKind::DroneCore => material_kind::EMISSIVE_TECH,
                };
                let rot = Quat::from_rotation_y(b.yaw_rad) * Quat::from_rotation_x(b.pitch_rad);
                props.push_box(
                    Vec3::from_array(b.center),
                    Vec3::from_array(b.half_extents),
                    rot,
                    [b.color_rgba[0], b.color_rgba[1], b.color_rgba[2]],
                    b.roughness,
                    b.metallic,
                    b.emissive_strength,
                    mat,
                );
            };

        let push_sport_mesh =
            |props: &mut FernbankWorldPropsPass, mesh: &crate::fernbank_sports::SportPropMesh| {
                let (mat, roughness, metallic) = if mesh.label.contains("rail") {
                    (material_kind::BRUSHED_STEEL, 0.24, 0.88)
                } else if mesh.label.contains("kicker")
                    || mesh.label.contains("trench")
                    || mesh.label.contains("snow")
                {
                    (material_kind::SNOW_PACK, 0.68, 0.02)
                } else if mesh.label.contains("quarter_pipe") {
                    (material_kind::CONCRETE, 0.82, 0.06)
                } else {
                    (material_kind::GENERIC_PBR, 0.45, 0.25)
                };
                for tri in mesh.indices.chunks_exact(3) {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= mesh.vertices.len()
                        || i1 >= mesh.vertices.len()
                        || i2 >= mesh.vertices.len()
                    {
                        continue;
                    }
                    let mk = |v: &crate::fernbank_sports::SportPropVertex| {
                        PropVertex::new(
                            Vec3::from_array(v.position),
                            Vec3::from_array(v.normal),
                            v.uv,
                            [v.color[0], v.color[1], v.color[2]],
                            roughness,
                            metallic,
                            0.0,
                            mat,
                            v.color[3],
                        )
                    };
                    props.push_opaque_triangle(
                        mk(&mesh.vertices[i0]),
                        mk(&mesh.vertices[i1]),
                        mk(&mesh.vertices[i2]),
                    );
                }
            };

        let is_static_arena_box = |b: &crate::fernbank_zones::ArenaPropBox| {
            use crate::fernbank_zones::ArenaPropKind;
            matches!(
                b.kind,
                ArenaPropKind::RangeFloorPad | ArenaPropKind::CoverWall | ArenaPropKind::BarrierLow
            )
        };
        let is_dynamic_sport_mesh = |mesh: &crate::fernbank_sports::SportPropMesh| {
            mesh.label.contains("trench") || mesh.label.contains("skateboard")
        };

        // 0. Static GPU Prop Cache (uploaded once to GPU VRAM with zero per-frame re-upload).
        if !props.has_static_opaque() {
            push_vehicle_indexed(
                props,
                &vehicle_data.world_prop_vertices,
                &vehicle_data.world_prop_indices,
                material_kind::CONCRETE,
            );
            for b in voyager_boxes {
                if is_static_arena_box(b) {
                    push_arena_box(props, b);
                }
            }
            for mesh in sports_meshes {
                if !is_dynamic_sport_mesh(mesh) {
                    push_sport_mesh(props, mesh);
                }
            }
            if let (Some(pop), Some(extra)) = (
                self.world_population.as_ref(),
                self.fernbank_extra_cooked_meshes.as_ref(),
            ) {
                for p in pop.static_props() {
                    if cooked_mesh_id_for_prop(p.kind).is_none()
                        && let Some(mesh) = extra.get(&p.kind)
                    {
                        let model = Mat4::from_cols_array_2d(&p.to_col_major_mat4());
                        props.push_cooked_mesh(mesh, model, p.tint_rgb, None);
                    }
                }
            }
            props.commit_static_opaque();
        }

        // 0b. Static & Dynamic FernbankWorldPopulation cooked `.fpa` & `.fpm` instances.
        for &(cid, model, tint) in &self.fernbank_static_cooked_instances {
            props.push_cooked_instance(cid, model, tint, None);
        }
        for (cid, model, tint) in fernbank_fluid_flux_waterfall_rock_placements() {
            props.push_cooked_instance(cid, model, tint, None);
        }
        if let Some(pop) = &self.world_population {
            pop.dynamic_props_into(time_s, &mut self.fernbank_dynamic_props);
            for p in &self.fernbank_dynamic_props {
                let model = Mat4::from_cols_array_2d(&p.to_col_major_mat4());
                if let Some(cid) = cooked_mesh_id_for_prop(p.kind)
                    && props.has_cooked_mesh(cid)
                {
                    props.push_cooked_instance(cid, model, p.tint_rgb, None);
                } else if let Some(extra) = &self.fernbank_extra_cooked_meshes
                    && let Some(mesh) = extra.get(&p.kind)
                {
                    props.push_cooked_mesh(mesh, model, p.tint_rgb, None);
                }
            }
        }

        // 1. Live 3D Deformable CitySample Vehicle (real cooked FPSKIN01 or procedural fallback) + debris.
        let poses = self.fernbank_cooked_poses;
        let veh_cooked_id = match poses.vehicle_archetype {
            crate::fernbank_vehicles::VehicleArchetype::ApexGT => CookedMeshId::VehicleChallenger,
            crate::fernbank_vehicles::VehicleArchetype::VanguardMuscle => {
                CookedMeshId::VehicleBmw1m
            }
            crate::fernbank_vehicles::VehicleArchetype::Outlander4x4 => {
                CookedMeshId::VehicleGuntruck
            }
        };
        if props.has_cooked_mesh(veh_cooked_id) {
            let veh_model = vehicle_model_matrix(
                poses.vehicle_pos,
                poses.vehicle_yaw_rad,
                poses.vehicle_pitch_rad,
                poses.vehicle_roll_rad,
                poses.vehicle_ride_height_m,
            );
            props.push_cooked_instance(veh_cooked_id, veh_model, None, None);
        } else {
            push_vehicle_indexed(
                props,
                &vehicle_data.chassis_vertices,
                &vehicle_data.chassis_indices,
                material_kind::CAR_PAINT,
            );
            push_vehicle_indexed(
                props,
                &vehicle_data.wheel_vertices,
                &vehicle_data.wheel_indices,
                material_kind::TIRE_RUBBER,
            );
        }
        push_vehicle_indexed(
            props,
            &vehicle_data.debris_vertices,
            &vehicle_data.debris_indices,
            material_kind::CAR_PAINT,
        );

        // 2. Live 3D Voyager Tactical Arena pop-up steel targets & 3 orbiting Nighthawk drones.
        for b in voyager_boxes {
            if !is_static_arena_box(b) {
                if b.kind == crate::fernbank_zones::ArenaPropKind::ArmoredDrone
                    && props.has_cooked_mesh(CookedMeshId::VoyagerNighthawkDrone)
                {
                    let rot = Quat::from_rotation_y(b.yaw_rad) * Quat::from_rotation_x(b.pitch_rad);
                    let model = Mat4::from_rotation_translation(rot, Vec3::from_array(b.center));
                    let tint = (b.emissive_strength > 0.0).then_some([1.0, 0.55, 0.22]);
                    props.push_cooked_instance(
                        CookedMeshId::VoyagerNighthawkDrone,
                        model,
                        tint,
                        None,
                    );
                } else {
                    push_arena_box(props, b);
                }
            }
        }

        // 3. Live 3D X-Tricky snowboard & carved trenches + Skate3 carbon skateboard.
        if props.has_cooked_mesh(CookedMeshId::SportSnowboard) {
            let snow_rot = Quat::from_rotation_y(-poses.snowboard_yaw_rad)
                * Quat::from_rotation_x(poses.snowboard_pitch_rad)
                * Quat::from_rotation_z(poses.snowboard_roll_rad);
            let snow_pos =
                Vec3::from_array(poses.snowboard_pos) + snow_rot * Vec3::new(0.0, 0.03, 0.0);
            props.push_cooked_instance(
                CookedMeshId::SportSnowboard,
                Mat4::from_rotation_translation(snow_rot, snow_pos),
                None,
                None,
            );
        }
        for mesh in sports_meshes {
            if mesh.label == "skate3_live_skateboard"
                && props.has_cooked_mesh(CookedMeshId::SportSkateboard)
            {
                let skate_rot = Quat::from_rotation_y(-poses.skateboard_yaw_rad)
                    * Quat::from_rotation_x(poses.skateboard_pitch_rad)
                    * Quat::from_rotation_z(poses.skateboard_roll_rad);
                let skate_pos =
                    Vec3::from_array(poses.skateboard_pos) - skate_rot * Vec3::new(0.0, 0.06, 0.0);
                props.push_cooked_instance(
                    CookedMeshId::SportSkateboard,
                    Mat4::from_rotation_translation(skate_rot, skate_pos),
                    None,
                    None,
                );
            } else if is_dynamic_sport_mesh(mesh) {
                push_sport_mesh(props, mesh);
            }
        }

        // 4. Live 3D Articulated Enemies.
        for enemy in &self.fernbank_enemy_snapshots {
            use foreplay_sim::fernbank_encounter::{EnemyAiBehavior, EnemyArchetype};
            let arch = match enemy.archetype {
                EnemyArchetype::BanditRaider => EnemyModelArchetype::BanditRaider,
                EnemyArchetype::ShieldSentinel => EnemyModelArchetype::ShieldSentinel,
                EnemyArchetype::WildWolf => EnemyModelArchetype::WildWolf,
                EnemyArchetype::CoastalStalker => EnemyModelArchetype::CoastalStalker,
            };
            let state = if !enemy.is_alive() {
                EnemyTelegraphState::Defeated
            } else if enemy.behavior == EnemyAiBehavior::Staggered
                || enemy.counter_crit_window_ticks > 0
            {
                EnemyTelegraphState::Staggered
            } else if matches!(enemy.behavior, EnemyAiBehavior::Telegraphing { .. }) {
                EnemyTelegraphState::Windup
            } else {
                EnemyTelegraphState::Patrol
            };
            let facing_yaw = (-enemy.facing.x).atan2(-enemy.facing.z);
            if enemy.archetype != EnemyArchetype::WildWolf && self.fernbank_enemy_actor.is_some() {
                props.push_ground_telegraph_ring(enemy.position, facing_yaw, arch, state, time_s);
            } else {
                props.push_articulated_enemy(
                    enemy.position,
                    facing_yaw,
                    arch,
                    state,
                    enemy.health_fraction(),
                    time_s,
                );
            }
        }

        // 5. Live 3D Ocean Wildlife (Hammerhead Sharks & Sea Turtles, with procedural fallback).
        for animal in &self.fernbank_ocean_transforms {
            let cooked_id = match animal.species {
                OceanSpecies::CoastalDolphin | OceanSpecies::DeepLeviathan => {
                    CookedMeshId::WildlifeHammerheadShark
                }
                OceanSpecies::SchoolingFish | OceanSpecies::MantaRay => {
                    CookedMeshId::WildlifeSeaTurtle
                }
            };
            if props.has_cooked_mesh(cooked_id) {
                let tail_sway =
                    Quat::from_rotation_y((time_s * 3.5 + animal.swim_tail_phase).sin() * 0.08);
                let model = Mat4::from_scale_rotation_translation(
                    Vec3::splat(animal.scale.max(0.2)),
                    animal.rotation * tail_sway,
                    animal.position,
                );
                props.push_cooked_instance(cooked_id, model, None, None);
            } else {
                let kind = match animal.species {
                    OceanSpecies::CoastalDolphin | OceanSpecies::DeepLeviathan => {
                        OceanWildlifeKind::Dolphin
                    }
                    OceanSpecies::SchoolingFish | OceanSpecies::MantaRay => {
                        OceanWildlifeKind::ReefFish
                    }
                };
                let fwd = animal.rotation * Vec3::NEG_Z;
                let yaw = (-fwd.x).atan2(-fwd.z);
                let pitch = fwd.y.clamp(-0.99, 0.99).asin();
                props.push_dolphin_or_fish(
                    animal.position,
                    yaw,
                    pitch,
                    kind,
                    animal.scale,
                    time_s + animal.swim_tail_phase * 0.15,
                );
            }
        }

        // 6. Live 3D Sky Seagulls & Pelicans.
        for bird in &self.fernbank_sky_transforms {
            let fwd = bird.rotation * Vec3::NEG_Z;
            let yaw = (-fwd.x).atan2(-fwd.z);
            let scale = match bird.species {
                BirdSpecies::CoastalSeagull => 1.0,
                BirdSpecies::BrownPelican => 1.35,
            };
            props.push_seagull(
                bird.position,
                yaw,
                bird.soaring_bank_rad,
                scale,
                bird.wing_flap_phase,
            );
        }

        // 7. Anchored Coastal Bay Yacht, FluidFlux Boats & Channel Buoys (wave heave/roll).
        let water_y = poses.water_surface_y;
        if props.has_cooked_mesh(CookedMeshId::FluidFluxBoat) {
            for (model, tint) in fernbank_fluid_flux_boat_placements(water_y, time_s) {
                props.push_cooked_instance(CookedMeshId::FluidFluxBoat, model, tint, None);
            }
        }
        if props.has_cooked_mesh(CookedMeshId::CoastalYacht) {
            let yacht_heave = (time_s * 0.85).sin() * 0.14;
            let yacht_roll = (time_s * 0.65).cos() * 0.025;
            let yacht_rot = Quat::from_rotation_y(-0.55) * Quat::from_rotation_z(yacht_roll);
            props.push_cooked_instance(
                CookedMeshId::CoastalYacht,
                Mat4::from_rotation_translation(
                    yacht_rot,
                    Vec3::new(26.0, water_y + yacht_heave, 38.0),
                ),
                None,
                None,
            );
        }
        if props.has_cooked_mesh(CookedMeshId::CoastalBuoy) {
            for (idx, (bx, bz)) in [(12.0_f32, 24.0_f32), (-14.0_f32, 32.0_f32)]
                .iter()
                .enumerate()
            {
                let phase = time_s * 1.4 + idx as f32 * 1.9;
                let bob_y = phase.sin() * 0.09;
                let sway = Quat::from_rotation_z(phase.cos() * 0.07)
                    * Quat::from_rotation_x((phase * 0.8).sin() * 0.06);
                props.push_cooked_instance(
                    CookedMeshId::CoastalBuoy,
                    Mat4::from_rotation_translation(sway, Vec3::new(*bx, water_y + bob_y, *bz)),
                    None,
                    None,
                );
            }
        }

        // 4. Stage live 3D Translucent Waterfall Curtain + rock-ledge splashes for post-water draw.
        self.fernbank_waterfall_layers.clear();
        let stage_ribbon = |verts: &[crate::fernbank_waterfall::WaterfallVertex],
                            indices: &[u32],
                            alpha: f32|
         -> WaterfallLayerStaging {
            let mut positions = Vec::with_capacity(verts.len());
            let mut normals = Vec::with_capacity(verts.len());
            let mut uvs = Vec::with_capacity(verts.len());
            let mut foam_weights = Vec::with_capacity(verts.len());
            for v in verts {
                positions.push(v.position);
                normals.push(v.normal);
                uvs.push(v.uv);
                foam_weights.push(v.foam_weight);
            }
            WaterfallLayerStaging {
                positions,
                normals,
                uvs,
                foam_weights,
                indices: indices.to_vec(),
                alpha,
            }
        };
        if !waterfall.indices.is_empty() {
            self.fernbank_waterfall_layers.push(stage_ribbon(
                &waterfall.vertices,
                &waterfall.indices,
                0.90,
            ));
        }
        for ledge in &waterfall.ledge_splashes {
            if !ledge.indices.is_empty() {
                self.fernbank_waterfall_layers.push(stage_ribbon(
                    &ledge.vertices,
                    &ledge.indices,
                    0.82,
                ));
            }
        }
    }
    pub(crate) fn set_fernbank_enemies(
        &mut self,
        director: &foreplay_sim::fernbank_encounter::FernbankEncounterDirector,
    ) {
        if self.profile == AssetProfile::Fernbank {
            crate::fernbank_enemies::snapshot_enemies_from_director(
                director,
                &mut self.fernbank_enemy_snapshots,
            );
        }
    }
    pub(crate) fn clear_fernbank_enemies(&mut self) {
        self.fernbank_enemy_snapshots.clear();
    }
    pub(crate) fn set_fernbank_micro_camera(&mut self, lens_wetness: f32, camera_offset: Vec3) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_lens_wetness = if lens_wetness.is_finite() {
                lens_wetness.clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.fernbank_camera_offset = if camera_offset.is_finite() {
                camera_offset
            } else {
                Vec3::ZERO
            };
        }
    }
    pub(crate) fn spawn_fernbank_tracer(&mut self, origin: Vec3, dir: Vec3, color: [f32; 3]) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_tracer(origin.to_array(), dir.to_array(), color);
        }
    }
    pub(crate) fn spawn_fernbank_tracer_with_lifetime(
        &mut self,
        origin: Vec3,
        dir: Vec3,
        color: [f32; 3],
        max_age_s: f32,
    ) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_tracer_with_lifetime(origin.to_array(), dir.to_array(), color, max_age_s);
        }
    }
    pub(crate) fn spawn_fernbank_muzzle_flash(&mut self, origin: Vec3, dir: Vec3) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_muzzle_flash(origin.to_array(), dir.to_array());
        }
    }
    pub(crate) fn spawn_fernbank_parry_sparks(&mut self, origin: Vec3, normal: Vec3) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_parry_sparks(origin.to_array(), normal.to_array());
        }
    }
    pub(crate) fn update_fernbank_causal_field(
        &mut self,
        vortex_center: Vec3,
        vortex_omega: f32,
        wind_dir: Vec3,
    ) {
        if self.profile == AssetProfile::Fernbank
            && let Some(cf) = &mut self.causal_field
        {
            cf.update_field(vortex_center, vortex_omega, wind_dir);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_fernbank_causal_splat(
        &mut self,
        pos: Vec3,
        vel: Vec3,
        scale: Vec3,
        color_rgb: [f32; 3],
        opacity: f32,
        material: CausalMaterialKind,
        compliance: f32,
        damping: f32,
        max_age_s: f32,
    ) {
        if self.profile == AssetProfile::Fernbank
            && let Some(cf) = &mut self.causal_field
        {
            cf.spawn(
                pos, vel, scale, color_rgb, opacity, material, compliance, damping, max_age_s,
            );
        }
    }
    pub(crate) fn trigger_fernbank_causal_shockwave(
        &mut self,
        center: Vec3,
        base_radius: f32,
        impulse_strength: f32,
        shell_width: f32,
        wave_speed: f32,
    ) {
        if self.profile == AssetProfile::Fernbank
            && let Some(cf) = &mut self.causal_field
        {
            cf.trigger_shockwave(
                center,
                base_radius,
                impulse_strength,
                shell_width,
                wave_speed,
            );
        }
    }
    pub(crate) fn clear_fernbank_causal_splats(&mut self) {
        if let Some(cf) = &mut self.causal_field {
            cf.clear();
        }
    }
    #[allow(dead_code)]
    pub(crate) fn sync_megawave_runtime(
        &mut self,
        d: &Device,
        q: &Queue,
        runtime: &foreplay_player::MegawaveWorldRuntime,
        eye: Vec3,
        sun_dir: Vec3,
    ) {
        if let Some(cf) = &mut self.causal_field {
            let cards = runtime.continuum.palette.gpu_cards();
            let relight_u = runtime.build_relight_uniforms(eye, sun_dir);
            cf.set_relightable_clusters(
                d,
                q,
                &runtime.relight_splats,
                &runtime.cluster_bindings,
                &runtime.cluster_deltas,
                &cards,
                relight_u,
            );
            cf.update_cluster_deltas(q, &runtime.cluster_deltas, relight_u);
        }
    }
    #[cfg(test)]
    pub(crate) fn is_fernbank_driving_occupied(&self) -> bool {
        self.fernbank_driving_occupied
    }
    #[cfg(test)]
    pub(crate) fn active_fernbank_causal_splats(&self) -> usize {
        self.causal_field.as_ref().map_or(0, |cf| cf.active_count())
    }
    #[cfg(test)]
    pub(crate) fn active_fernbank_tracers(&self) -> usize {
        self.vfx.as_ref().map_or(0, |vfx| vfx.active_tracer_count())
    }
    #[cfg(test)]
    pub(crate) fn clear_fernbank_tracers(&mut self) {
        if let Some(vfx) = &mut self.vfx {
            vfx.clear_tracers();
        }
    }
    pub(crate) fn people(&self) -> (usize, usize) {
        (self.residents.visible(), self.residents.len())
    }
    pub(crate) fn vegetation(&self) -> (usize, usize) {
        self.grove.as_ref().map_or((0, 0), flora::Grove::counts)
    }
    pub(crate) fn stats(&self) -> (usize, usize, usize) {
        (
            self.surface.visible(),
            self.surface.loaded,
            self.surface.missing,
        )
    }
    pub(crate) fn draw(
        &mut self,
        d: &Device,
        q: &Queue,
        output: &Texture,
        game: &Campaign,
        zoom: f32,
        world: bool,
        pins: bool,
        paint: impl FnMut(&mut egui::Ui),
    ) -> Result<(), String> {
        let (w, h) = (output.width(), output.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let mut encoder = d.create_command_encoder(&Default::default());
        let screen = output.create_view(&Default::default());
        let game_time = game.tick as f64 / 120.;
        let time = self.lens.map_or(game_time, |l| l.time);
        if world {
            if self.profile == AssetProfile::Fernbank
                && let Some(fp) = &mut self.fluid_particles
            {
                let fp_dt = self.fluid_last_time.map_or(1.0 / 60.0, |prev| {
                    (time - prev).clamp(1.0 / 240.0, 0.1) as f32
                });
                self.fluid_last_time = Some(time);
                fp.config_mut().mist_updraft = 2.2 + 2.8 * self.fernbank_flood_surge;
                fp.config_mut().impact_radial_expand = 3.6 + 3.4 * self.fernbank_flood_surge;
                fp.upload_uniforms(q, fp_dt);
                fp.encode_step(&mut encoder);
            }
            self.prewarm(d, self.golden)?;
            let ratio = w as f32 / h as f32;
            // Mirrors the active camera cut (MovieSceneCameraCutTrack). Preserve
            // roll and the horizontal angle. Use relative coordinates even at
            // the highest camera key so nearby surfaces keep their precision.
            let shot = game.play.cinematic().filter(|_| self.lens.is_none());
            let (mut eye, mut look, target_horizontal, player_cam) = self
                .lens
                .map(|l| (l.eye, l.focus, l.fov, false))
                .or_else(|| {
                    shot.as_ref().map(|s| {
                        (
                            s.eye,
                            s.eye + s.forward * 25.,
                            s.horizontal_fov.to_degrees(),
                            false,
                        )
                    })
                })
                .or_else(|| angling(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| hearth_camera(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| crossing(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| conversation(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| {
                    if self.profile == AssetProfile::Fernbank {
                        self.fernbank_camera_override
                            .map(|(ov_eye, ov_look, ov_vfov)| {
                                let horiz = 2.0
                                    * ((ov_vfov.to_radians() * 0.5).tan() * ratio)
                                        .atan()
                                        .to_degrees();
                                (ov_eye, ov_look, horiz.clamp(22.0, 112.0), true)
                            })
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| {
                    let (eye, look) = game.camera_facing(zoom, self.follow);
                    (
                        eye,
                        look,
                        if game.player.first_person {
                            if self.profile == AssetProfile::Fernbank {
                                (game.tuning.first_fov + 12.0).min(104.0)
                            } else {
                                game.tuning.first_fov
                            }
                        } else {
                            game.tuning.fov
                        },
                        true,
                    )
                });
            if self.profile == AssetProfile::Fernbank && player_cam {
                eye += self.fernbank_camera_offset;
                look += self.fernbank_camera_offset;
            }
            let horizontal = if self.profile == AssetProfile::Fernbank && player_cam {
                let dt = self
                    .smooth_fov_time
                    .map_or(0.0, |prev| (time - prev).max(0.0) as f32);
                let next = blend_smooth_fov(self.smooth_fov, target_horizontal, dt);
                self.smooth_fov = Some(next);
                self.smooth_fov_time = Some(time);
                next
            } else {
                self.smooth_fov = None;
                self.smooth_fov_time = None;
                target_horizontal
            };
            let vertical = 2. * ((horizontal.to_radians() * 0.5).tan() / ratio).atan();
            let orientation = if let Some(s) = shot {
                let back = -s.forward.normalize();
                let right = s.up.cross(back).normalize();
                let up = back.cross(right);
                Mat4::from_cols(
                    right.extend(0.),
                    up.extend(0.),
                    back.extend(0.),
                    bevy_math::Vec4::W,
                )
                .transpose()
            } else {
                look_at(Vec3::ZERO, look - eye)
            };
            let relative = proj::perspective(vertical, ratio, 0.065, 2250.) * orientation;
            let clip = relative * Mat4::from_translation(-eye);
            if !clip.is_finite() {
                return Err("Invalid camera".into());
            }
            self.last_clip = Some((clip, eye));
            for &(index, node) in &game.pickup_parts {
                self.surface.set_hidden(index, game.play.taken(node));
                let base = game
                    .placements
                    .get(index)
                    .ok_or("Unknown pickup placement")?
                    .matrix;
                self.surface.move_pickup(
                    index,
                    Mat4::from_translation(game.play.pickup_offset(node)) * base,
                )?;
            }
            for (index, model) in game.symbol_motion() {
                self.surface.place(index, model)?;
            }
            for (index, model) in game.floor.doors() {
                self.surface.place(index, model)?;
            }
            if let Some((i, m)) = game.ping_target() {
                self.surface.place(i, m)?;
            }
            self.link.ping_camera(clip, eye, look);
            let sky = if let Some(lens) = self.lens {
                self.sky.scenic(time, lens.hour)
            } else {
                self.sky.update(time, game.play.environment_request());
                self.sky.sample(time)
            };
            self.surface.detail.configure(d, q, self.golden, sky.wet)?;
            self.land.style(self.golden);
            self.land.water_motion(game.player.velocity, w, horizontal);
            self.actor.sun(sky.light);
            self.residents.sun(sky.light);
            self.link.sun(sky.light);
            self.land
                .prepare(q, clip, eye, game.player.position, time as f32, sky);
            let speed = game.player.velocity.with_y(0.).length();
            use crate::hyper_actor::ActorMode;
            use foreplay_physics::expedition::Mode;
            use foreplay_player::hyper::session::{CROUCH, INTERACT};
            self.actor.outfit(d, q, game.play.hero().equipped())?;
            if self.profile == AssetProfile::Fernbank {
                self.actor.prepare_fernbank_curves();
            }
            self.link.look(self.actor.look());
            self.actor.equip_jetpack(game.jet);
            self.actor.mode(match game.player.mode {
                _ if game.player.jetpack_active() => ActorMode::Jetpack,
                Mode::Swimming => ActorMode::Swim,
                Mode::Vaulting => ActorMode::Dodge,
                Mode::Recovering => ActorMode::Land,
                Mode::Airborne if game.player.velocity.y > 0. => ActorMode::Jump,
                Mode::Airborne => ActorMode::Fall,
                _ if game.last_command.buttons & INTERACT != 0 => ActorMode::Interact,
                _ if game.last_command.buttons & CROUCH != 0 => ActorMode::Crouch,
                _ => ActorMode::Ground,
            });
            self.actor.context(game);
            let replica = game.replica();
            self.actor.replica(replica);
            let body = if self.lens.is_none() && shot.is_none() {
                self.actor.body_clip(game, clip, eye)
            } else {
                None
            };
            self.actor
                .prepare_player(q, body.unwrap_or(clip), eye, game, speed, game_time);
            let hide_driving_actor =
                self.profile == AssetProfile::Fernbank && self.fernbank_driving_occupied;
            let mut props = self
                .rail
                .as_ref()
                .map_or_else(Vec::new, |r| r.props(game.player.position, game.riding()));
            if self.lens.is_none() && !game.player.first_person && !hide_driving_actor {
                for (asset, model) in self.actor.equipment_models(&game.play)? {
                    props.push((asset, model, Vec::new()));
                }
            }
            self.link.action(self.actor.action());
            self.link.prepare(d, q, clip, eye, time);
            if self.lens.is_none()
                && !game.player.first_person
                && !hide_driving_actor
                && replica.spawned()
                && let Some(m) = self.actor.head_socket()
            {
                props.push((1_000_001, m, Vec::new()));
            }
            if let Some(m) = self.link.replica_cube() {
                props.push((1_000_001, m, Vec::new()));
            }
            crate::hyper_geometry::field::draw(game, &mut props);
            crate::hyper_geometry::field::gates::present(game, &self.surface, &mut props);
            self.surface.sync_props(game.play.build_draws(), props)?;
            let sun = sunlight(eye, look, sky.light);
            if self.golden && self.features.cover && self.grove.is_none() {
                self.grove = Some(flora::Grove::new(
                    d,
                    q,
                    &self.bank,
                    game,
                    &self.cover_archive,
                )?);
            }
            if let Some(g) = &mut self.grove {
                g.prepare(
                    q,
                    &self.surface,
                    game,
                    flora::Lighting {
                        eye,
                        clip,
                        sun,
                        sky,
                        time: time as f32,
                    },
                )?;
            }
            for (index, pose) in game.moving_display_parts() {
                self.surface.place(index, pose)?;
            }
            let preview = self.residents.showing_treasure();
            for &(i, inv) in &self.placards {
                let model = game.placements[i].matrix;
                let nearest = |pos: Vec3| {
                    let p = inv
                        .transform_point3(pos)
                        .clamp(Vec3::splat(-50.), Vec3::splat(50.));
                    pos.distance_squared(model.transform_point3(p))
                };
                self.surface.set_hidden(
                    i,
                    (!game.player.first_person && nearest(eye) < 2.56)
                        || (preview && nearest(look) < 5.3),
                );
            }
            for (i, enabled) in game.village_parts().chain(game.cube_parts()) {
                self.surface.set_hidden(i, !enabled);
            }
            self.signs.paint_meters(game, &mut self.surface)?;
            for (i, rgb) in game.color_boxes() {
                self.surface.tint(i, rgb)?;
            }
            self.surface.prepare(q, clip, eye, sky.light);
            self.residents.behavior(game);
            self.residents
                .conversation(game.play.narrative_actor(), game.play.narrative_montage());
            self.residents
                .prepare(q, clip, eye, game.player.position, game_time);
            if self.profile == AssetProfile::Fernbank
                && let Some(enemy_actor) = &mut self.fernbank_enemy_actor
            {
                use foreplay_sim::fernbank_encounter::{EnemyAiBehavior, EnemyArchetype};
                enemy_actor.sun(sky.light);
                enemy_actor.prepare_camera(q, clip, eye);
                if self.optics.shadows {
                    enemy_actor.prepare_shadow(q, sun);
                }
                for inst in &mut self.fernbank_enemy_instances {
                    inst.visible = false;
                    inst.casts = false;
                }
                let mut idx = 0usize;
                for enemy in &self.fernbank_enemy_snapshots {
                    if !enemy.is_alive() || enemy.archetype == EnemyArchetype::WildWolf {
                        continue;
                    }
                    if idx >= self.fernbank_enemy_instances.len() {
                        self.fernbank_enemy_instances
                            .push(enemy_actor.create_instance(d));
                    }
                    let facing_yaw = (-enemy.facing.x).atan2(-enemy.facing.z);
                    let rot = Quat::from_rotation_y(facing_yaw + std::f32::consts::FRAC_PI_2);
                    let scale = match enemy.archetype {
                        EnemyArchetype::ShieldSentinel => 1.10,
                        EnemyArchetype::CoastalStalker => 0.95,
                        _ => 1.0,
                    };
                    let xf = Mat4::from_scale_rotation_translation(
                        Vec3::splat(scale),
                        rot,
                        enemy.position,
                    );
                    let (clip_name, weight) = if enemy.behavior == EnemyAiBehavior::Staggered
                        || enemy.counter_crit_window_ticks > 0
                    {
                        (Some("break_0"), 1.0)
                    } else if matches!(enemy.behavior, EnemyAiBehavior::Telegraphing { .. }) {
                        (Some("single_2558"), 1.0)
                    } else if enemy.behavior == EnemyAiBehavior::Chasing {
                        (Some("run"), 1.0)
                    } else if matches!(
                        enemy.behavior,
                        EnemyAiBehavior::Patrolling | EnemyAiBehavior::Investigating
                    ) {
                        (Some("walk"), 1.0)
                    } else {
                        (None, 0.0)
                    };
                    let dist = eye.distance(enemy.position + Vec3::Y * 0.95);
                    let visible = dist < 120.0;
                    let casts = dist < 34.0;
                    let phase_time = game_time + (enemy.id as f64) * 0.73;
                    enemy_actor.prepare_extra_instance(
                        q,
                        &mut self.fernbank_enemy_instances[idx],
                        xf,
                        clip_name,
                        phase_time,
                        weight,
                        visible,
                        casts,
                    );
                    idx += 1;
                }
            }
            self.signs.prepare(
                q,
                clip,
                eye,
                if game.player.first_person { 0.18 } else { 1.75 },
                Some(game),
            );
            if let Some(w) = &mut self.wisps {
                w.prepare(q, game, clip, eye);
            }
            self.optics.emitters(game, eye, clip);
            if self.optics.shadows {
                self.surface.prepare_shadow(q, sun);
                self.actor.prepare_shadow(q, sun);
                self.residents.prepare_shadow(q, sun);
                self.link.prepare_shadow(q, sun);
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Sunlight"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &self.optics.shadow,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.surface.draw_shadow(&mut pass);
                if let Some(g) = &self.grove {
                    g.draw(&mut pass, &self.surface, true);
                }
                if self.lens.is_none() && !hide_driving_actor {
                    self.actor.draw_shadow(&mut pass);
                }
                self.residents.draw_shadow(&mut pass);
                if self.profile == AssetProfile::Fernbank
                    && let Some(enemy_actor) = &self.fernbank_enemy_actor
                {
                    for inst in &self.fernbank_enemy_instances {
                        enemy_actor.draw_instance_shadow(&mut pass, inst);
                    }
                }
                self.link.draw_shadow(&mut pass);
            }
            let scene = self.optics.prepare(
                d,
                q,
                [w, h],
                relative.inverse(),
                sun * Mat4::from_translation(eye),
                (sky, eye, time as f32),
            );
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Mounted level"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &scene.color,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::BLACK),
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &scene.depth,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.land.draw_opaque(&mut pass, &self.surface.detail.group);
                self.surface.draw(&mut pass);
                if let Some(g) = &self.grove {
                    g.draw(&mut pass, &self.surface, false);
                }
                self.residents.draw(&mut pass);
                if self.profile == AssetProfile::Fernbank
                    && let Some(enemy_actor) = &self.fernbank_enemy_actor
                {
                    for inst in &self.fernbank_enemy_instances {
                        enemy_actor.draw_instance(&mut pass, inst);
                    }
                }
                self.link.draw(&mut pass);
                if !hide_driving_actor {
                    if body.is_some() {
                        self.actor.draw_body(&mut pass);
                    } else if self.lens.is_none()
                        && !game.player.first_person
                        && eye.distance(game.player.position + Vec3::Y * 1.45) > 0.45
                    {
                        self.actor.draw(&mut pass)
                    }
                }
                if self.lens.is_none() && shot.is_none() {
                    self.signs.draw(&mut pass);
                }
                if self.lens.is_none()
                    && let Some(w) = &self.wisps
                {
                    w.draw(&mut pass);
                }
                if self.profile == AssetProfile::Fernbank
                    && let Some(props) = &mut self.world_props
                {
                    if self.fernbank_voyager_view.show_viewmodel && self.lens.is_none() {
                        let fwd = if let Some(s) = shot {
                            s.forward.normalize_or(Vec3::NEG_Z)
                        } else {
                            (look - eye).normalize_or(Vec3::NEG_Z)
                        };
                        let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
                        let up = right.cross(fwd);
                        let cam_rot = Quat::from_mat3(&Mat3::from_cols(right, up, -fwd));
                        props.push_voyager_1p_viewmodel(
                            eye,
                            cam_rot,
                            self.fernbank_voyager_view.weapon,
                            self.fernbank_voyager_view.optic,
                            self.fernbank_voyager_view.ads_blend,
                            self.fernbank_voyager_view.recoil,
                            time as f32,
                        );
                    }
                    props.upload_and_draw(
                        d,
                        q,
                        &mut pass,
                        clip,
                        eye,
                        sky.light,
                        time as f32,
                        self.fernbank_flood_surge,
                    );
                }
                if self.profile == AssetProfile::Hyper
                    && self.lens.is_none()
                    && let (Some(snap), Some(props)) =
                        (&self.hyper_demo_snapshot, &mut self.demo_props)
                {
                    stage_hyper_demo_props(props, snap, time as f32);
                    props.upload_and_draw(d, q, &mut pass, clip, eye, sky.light, time as f32, 0.0);
                }
            }
            if self.land.has_water() {
                self.land
                    .capture_scene_color(&mut encoder, &scene.color, [w, h]);
                self.land
                    .capture_scene_depth(&mut encoder, &scene.depth, [w, h]);
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Water refraction and SSR"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &scene.color,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &scene.depth,
                        depth_ops: Some(Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.land.draw_sea(&mut pass, &self.surface.detail.group);
            }
            if self.profile == AssetProfile::Fernbank {
                let mut draw_waterfall = false;
                if let Some(props) = &mut self.world_props {
                    props.clear();
                    for layer in &self.fernbank_waterfall_layers {
                        props.push_waterfall_indexed(
                            &layer.positions,
                            &layer.normals,
                            &layer.uvs,
                            &layer.foam_weights,
                            &layer.indices,
                            layer.alpha,
                        );
                    }
                    if self.lens.is_none() {
                        let t_s = time as f32;
                        let surge = self.fernbank_flood_surge;
                        let cam_fwd = (eye - Vec3::new(148.72, 2.5, -78.56))
                            .with_y(0.0)
                            .try_normalize()
                            .unwrap_or(Vec3::Z);
                        let cam_right = cam_fwd.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
                        for puff_i in 0..8usize {
                            let phase = ((t_s * 0.48) + (puff_i as f32) * 0.125).fract();
                            let ang = (puff_i as f32) * (std::f32::consts::TAU / 8.0) + t_s * 0.15;
                            let rad = (2.8 + 4.8 * phase) * (1.0 + 0.55 * surge);
                            let center = Vec3::new(
                                148.72 + ang.cos() * rad,
                                2.8 + phase * (4.4 + 2.6 * surge),
                                -78.56 + ang.sin() * rad,
                            );
                            let hw = (2.4 + 2.8 * phase) * (1.0 + 0.35 * surge);
                            let hh = (1.6 + 2.0 * phase) * (1.0 + 0.35 * surge);
                            let alpha =
                                (phase * 4.0).min(1.0) * (1.0 - phase) * (0.42 + 0.25 * surge);
                            props.push_waterfall_quad(
                                center - cam_right * hw + Vec3::Y * hh,
                                center + cam_right * hw + Vec3::Y * hh,
                                center + cam_right * hw - Vec3::Y * hh,
                                center - cam_right * hw - Vec3::Y * hh,
                                cam_fwd,
                                cam_fwd,
                                cam_fwd,
                                cam_fwd,
                                [0.0, 0.0],
                                [1.0, 0.0],
                                [1.0, 1.0],
                                [0.0, 1.0],
                                0.92,
                                alpha,
                            );
                        }
                        for &(xz, base_y, rgb) in &self.fernbank_zone_beacons {
                            props.push_zone_beacon(xz, base_y, rgb, t_s);
                        }
                    }
                    draw_waterfall = props.waterfall_vertex_count() > 0;
                }
                let draw_fluid_particles = self
                    .fluid_particles
                    .as_ref()
                    .is_some_and(|fp| fp.has_render_pipeline());
                if draw_waterfall || draw_fluid_particles {
                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Fernbank translucent waterfall curtain, particles & beacons"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: &scene.color,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: &scene.depth,
                            depth_ops: Some(Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    if draw_waterfall && let Some(props) = &mut self.world_props {
                        props.upload_and_draw(
                            d,
                            q,
                            &mut pass,
                            clip,
                            eye,
                            sky.light,
                            time as f32,
                            self.fernbank_flood_surge,
                        );
                    }
                    if let Some(fp) = &self.fluid_particles {
                        let cam_right = orientation
                            .row(0)
                            .truncate()
                            .try_normalize()
                            .unwrap_or(Vec3::X)
                            .to_array();
                        let cam_up = orientation
                            .row(1)
                            .truncate()
                            .try_normalize()
                            .unwrap_or(Vec3::Y)
                            .to_array();
                        let sun_dir = sky
                            .light
                            .try_normalize()
                            .unwrap_or(Vec3::new(0.45, 0.80, 0.39).normalize())
                            .to_array();
                        fp.encode_draw(
                            &mut pass,
                            q,
                            clip.to_cols_array_2d(),
                            cam_right,
                            cam_up,
                            sun_dir,
                            self.format,
                            TextureFormat::Depth32Float,
                        );
                    }
                }
            }
            self.surface.outline(
                &mut self.outliner,
                self.gallery_icon.as_ref(),
                d,
                q,
                &mut encoder,
                &self.bank,
                [w, h],
                scene,
                clip,
                game,
            );
            let vfx_depth = self.vfx.as_ref().map(|_| scene.depth.clone());
            if let Some(grade) = &self.grade {
                if self
                    .grade_target
                    .as_ref()
                    .is_none_or(|(sz, _)| *sz != [w, h])
                {
                    let intermediate = d
                        .create_texture(&TextureDescriptor {
                            label: Some("Fernbank pre-grade scene"),
                            size: Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: TextureDimension::D2,
                            format: self.format,
                            usage: TextureUsages::RENDER_ATTACHMENT
                                | TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        })
                        .create_view(&Default::default());
                    self.grade_target = Some(([w, h], intermediate));
                }
                let (_, grade_view) = self.grade_target.as_ref().unwrap();
                self.optics.finish(&mut encoder, grade_view, false);
                if let (Some(vfx), Some(depth_view)) = (&mut self.vfx, &vfx_depth) {
                    let vfx_dt = self
                        .vfx_last_time
                        .map_or(0.0, |prev| (time - prev).clamp(0.0, 0.1) as f32);
                    self.vfx_last_time = Some(time);
                    vfx.step_tracers(vfx_dt);

                    let cur_buttons = game.last_command.buttons;
                    let pressed = cur_buttons & !self.vfx_last_buttons;
                    self.vfx_last_buttons = cur_buttons;
                    if self.lens.is_none() {
                        use foreplay_player::hyper::session::{ALTERNATE, VAULT};
                        let (muzzle_origin, aim_dir) = fernbank_muzzle_ray(
                            eye,
                            look,
                            game.player.position,
                            game.player.first_person,
                        );
                        if pressed & ALTERNATE != 0 {
                            vfx.spawn_muzzle_flash(muzzle_origin.to_array(), aim_dir.to_array());
                        }
                        if pressed & VAULT != 0 {
                            let guard_origin =
                                game.player.position + Vec3::Y * 1.25 + aim_dir * 0.55;
                            vfx.spawn_parry_sparks(guard_origin.to_array(), (-aim_dir).to_array());
                        }
                        if self.fluid_particles.is_some() && vfx_dt > 0.0 {
                            self.fernbank_mist_accum += vfx_dt;
                            if self.fernbank_mist_accum >= 0.075 {
                                self.fernbank_mist_accum = 0.0;
                                if vfx.active_tracer_count() < 22
                                    && eye.distance(Vec3::new(145.5, 18.0, -83.0)) < 165.0
                                {
                                    let surge = self.fernbank_flood_surge;
                                    let t = time as f32;
                                    let ang = (t * 2.7).rem_euclid(std::f32::consts::TAU);
                                    let (s, c) = ang.sin_cos();
                                    let plunge = [
                                        148.72 + c * (2.4 + 2.2 * surge),
                                        2.75,
                                        -78.56 + s * (2.4 + 2.2 * surge),
                                    ];
                                    let lip = [142.0 + s * 2.1, 36.5, -88.0 + c * 1.5];
                                    vfx.spawn_tracer_with_lifetime(
                                        plunge,
                                        [c * 0.55, 0.82 + 0.25 * surge, s * 0.55],
                                        [0.86, 0.96, 1.02],
                                        0.28 + 0.12 * surge,
                                    );
                                    vfx.spawn_tracer_with_lifetime(
                                        lip,
                                        [0.58, -0.55, 0.81],
                                        [0.90, 0.97, 1.04],
                                        0.24 + 0.10 * surge,
                                    );
                                }
                            }
                        }
                    }

                    if let Some(cf) = &mut self.causal_field {
                        let mut causal_cam =
                            PerspectiveCamera3D::new(eye, vertical.to_degrees(), ratio);
                        causal_cam.near = 0.065;
                        causal_cam.far = 2250.0;
                        let fwd = (look - eye).normalize_or(Vec3::NEG_Z);
                        let up_ref = if fwd.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
                        causal_cam.look_at(look, up_ref);
                        cf.prepare_gpu(d, q, &mut encoder, depth_view, [w, h], &causal_cam, time);
                    }

                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Fernbank atmospheric VFX"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: grade_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    vfx.draw(
                        q,
                        &mut pass,
                        clip,
                        eye,
                        time as f32,
                        sky.wet,
                        sun_tint_for_sky(sky.light, sky.day),
                    );
                    if let Some(cf) = &mut self.causal_field {
                        cf.draw_composite(d, q, &mut pass, clip, eye);
                    }
                }
                let grade_wetness = sky.wet.max(self.fernbank_lens_wetness);
                grade.render(
                    d,
                    q,
                    &mut encoder,
                    grade_view,
                    &screen,
                    FernbankGradeParams::for_view(game.player.first_person, grade_wetness),
                );
            } else {
                self.optics.finish(&mut encoder, &screen, false);
            }
            if let Some(texture) = &self.save_preview {
                if let (Some(grade), Some((_, grade_view))) = (&self.grade, &self.grade_target) {
                    let grade_wetness = sky.wet.max(self.fernbank_lens_wetness);
                    grade.render(
                        d,
                        q,
                        &mut encoder,
                        grade_view,
                        &texture.create_view(&Default::default()),
                        FernbankGradeParams::for_view(game.player.first_person, grade_wetness),
                    );
                } else {
                    self.optics.finish(
                        &mut encoder,
                        &texture.create_view(&Default::default()),
                        true,
                    );
                }
            }
        }
        self.overlay(
            d, q, output, screen, encoder, game, time, world, pins, paint,
        )
    }
    pub(crate) fn overlay(
        &mut self,
        d: &Device,
        q: &Queue,
        output: &Texture,
        screen: TextureView,
        mut encoder: CommandEncoder,
        game: &Campaign,
        time: f64,
        world: bool,
        pins: bool,
        mut paint: impl FnMut(&mut egui::Ui),
    ) -> Result<(), String> {
        let (w, h) = (output.width(), output.height());
        let scale = scale([w, h]);
        self.fernbank_last_scale = scale;
        let mut raw = egui::RawInput {
            time: Some(time),
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(w as f32, h as f32) / scale,
            )),
            ..Default::default()
        };
        if self.profile == AssetProfile::Fernbank && self.fernbank_show_zone_map {
            raw.events.append(&mut self.fernbank_ui_events);
        } else {
            self.fernbank_ui_events.clear();
        }
        raw.viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        let mut clicked_zone_out: Option<usize> = None;
        let mut clicked_quick_warp_out: Option<crate::fernbank_hud::FernbankQuickWarp> = None;
        let mut ui = self.ui.run_ui(raw, |ui| {
            if world && pins {
                self.link.paint_pings(ui, game);
            }
            paint(ui);
            if self.profile == AssetProfile::Fernbank && world {
                if self.lens.is_none()
                    && let Some((clip, eye)) = self.last_clip
                {
                    self.fernbank_enemies.paint_enemies(
                        ui,
                        clip,
                        eye,
                        game.player.position,
                        time,
                        &self.fernbank_enemy_snapshots,
                    );
                }
                let hud_state = crate::fernbank_hud::FernbankHudState {
                    first_person: game.player.first_person,
                    speed_mps: game.player.velocity.with_y(0.).length(),
                    altitude_m: game.player.position.y,
                    wetness: self.sky.sample(time).wet,
                    show_hud: self.lens.is_none(),
                    zone_name: self.fernbank_zone_name,
                    mode_pill: self.fernbank_mode_pill.clone(),
                };
                let extras = crate::fernbank_hud::FernbankHudExtras {
                    show_zone_map: self.fernbank_show_zone_map,
                    voyager_optic: if game.player.first_person
                        && self.fernbank_voyager_view.show_viewmodel
                        && self.fernbank_voyager_view.ads_blend > 0.05
                    {
                        Some((
                            self.fernbank_voyager_view.optic_idx,
                            self.fernbank_voyager_view.ads_blend,
                        ))
                    } else {
                        None
                    },
                };
                let nav = crate::fernbank_hud::FernbankHudNavContext {
                    player_pos: game.player.position.to_array(),
                    player_yaw_rad: game.player.yaw,
                };
                let hud_out = crate::fernbank_hud::paint_fernbank_hud_with_actions(
                    ui,
                    &hud_state,
                    &extras,
                    Some(&nav),
                );
                if hud_out.clicked_zone.is_some() {
                    clicked_zone_out = hud_out.clicked_zone;
                }
                if hud_out.clicked_quick_warp.is_some() {
                    clicked_quick_warp_out = hud_out.clicked_quick_warp;
                }
            }
            self.link.paint(ui);
        });
        if clicked_zone_out.is_some() {
            self.fernbank_clicked_zone = clicked_zone_out;
        }
        if clicked_quick_warp_out.is_some() {
            self.fernbank_clicked_quick_warp = clicked_quick_warp_out;
        }
        for (id, set) in &ui.textures_delta.set {
            for change in set {
                self.hud.update_texture(d, q, *id, change);
            }
        }
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: ui.pixels_per_point,
        };
        let jobs = self.ui.tessellate(ui.shapes, ui.pixels_per_point);
        let extra = self.hud.update_buffers(d, q, &mut encoder, &jobs, &desc);
        {
            let pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Mounted HUD"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &screen,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: if world {
                            LoadOp::Load
                        } else {
                            LoadOp::Clear(Color::BLACK)
                        },
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.hud.render(&mut pass.forget_lifetime(), &jobs, &desc);
        }
        q.submit(extra.into_iter().chain([encoder.finish()]));
        for id in &ui.textures_delta.free {
            self.hud.free_texture(id)
        }
        ui.textures_delta.clear();
        Ok(())
    }
}

pub(crate) fn target(d: &Device, w: u32, h: u32) -> Texture {
    d.create_texture(&TextureDescriptor {
        label: Some("Hyper frame"),
        size: Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
pub(crate) fn pixels(d: &Device, q: &Queue, t: &Texture) -> Result<Vec<u8>, String> {
    let (w, h) = (t.width(), t.height());
    read_pixels(d, q, t, w, h, None)
}
pub(crate) fn preview_pixels(d: &Device, q: &Queue, t: &Texture) -> Result<Vec<u8>, String> {
    read_pixels(
        d,
        q,
        t,
        t.width(),
        t.height(),
        Some(std::time::Duration::from_secs(10)),
    )
}
fn read_pixels(
    d: &Device,
    q: &Queue,
    t: &Texture,
    w: u32,
    h: u32,
    timeout: Option<std::time::Duration>,
) -> Result<Vec<u8>, String> {
    let stride = (w * 4).next_multiple_of(256);
    let buffer = d.create_buffer(&BufferDescriptor {
        label: Some("Readback"),
        size: u64::from(h) * u64::from(stride),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = d.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        t.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(h),
            },
        },
        t.size(),
    );
    q.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let slice = buffer.slice(..);
    slice.map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(PollType::Wait {
        submission_index: None,
        timeout,
    })
    .map_err(|e| e.to_string())?;
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let bytes = slice.get_mapped_range().map_err(|e| e.to_string())?;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for row in bytes.chunks_exact(stride as usize) {
        pixels.extend_from_slice(&row[..w as usize * 4]);
    }
    if pixels.chunks_exact(4).all(|px| px == &pixels[..4]) {
        return Err("Empty frame".into());
    }
    Ok(pixels)
}
pub(crate) fn capture(d: &Device, q: &Queue, t: &Texture, path: &Path) -> Result<u64, String> {
    let pixels = pixels(d, q, t)?;
    let (w, h) = (t.width(), t.height());
    let digest = pixels.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    image::save_buffer(path, &pixels, w, h, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
    Ok(digest)
}

#[inline(never)]
fn create_demo_props_pass(
    d: &Device,
    format: TextureFormat,
) -> Result<Box<FernbankWorldPropsPass>, String> {
    Ok(Box::new(FernbankWorldPropsPass::new(
        d,
        format,
        TextureFormat::Depth32Float,
    )?))
}

fn stage_hyper_demo_props(
    props: &mut FernbankWorldPropsPass,
    snap: &HyperDemoSceneSnapshot,
    time_s: f32,
) {
    props.clear();
    if let Some(pond) = snap.pond {
        stage_demo_pond(props, pond);
    }
    if let Some(boss) = snap.boss {
        stage_demo_boss(props, boss, time_s);
    }
    for spot in &snap.gather_spots {
        stage_demo_gather_spot(props, *spot, time_s);
    }
    for station in &snap.stations {
        stage_demo_station(props, *station, time_s);
    }
    for arrow in &snap.arrows {
        stage_demo_arrow(props, *arrow);
    }
    for loot in &snap.loot_drops {
        stage_demo_loot(props, *loot, time_s);
    }
}

fn stage_demo_pond(props: &mut FernbankWorldPropsPass, pond: HyperDemoPondVisual) {
    let r = pond.radius_m.max(1.2);
    // Dark slate basin rim beneath water surface.
    props.push_cylinder(
        pond.center - Vec3::Y * 0.08,
        r + 0.35,
        0.09,
        Quat::IDENTITY,
        28,
        [0.16, 0.19, 0.21],
        0.86,
        0.02,
        0.0,
        material_kind::CONCRETE,
    );
    // Calm teal-jade water surface with caustic shader ripples (`is_lagoon` criteria).
    props.push_cylinder(
        pond.center + Vec3::Y * 0.02,
        r,
        0.03,
        Quat::IDENTITY,
        32,
        [0.08, 0.56, 0.62],
        0.07,
        0.02,
        0.05,
        material_kind::EMISSIVE_TECH,
    );
    // Subtle outer shoreline stones so the watering hole blends naturally into the clearing.
    for i in 0..18u32 {
        let a = (i as f32 / 18.0) * std::f32::consts::TAU;
        let radial = r + 0.38 + 0.14 * ((i * 7) as f32).sin();
        let pos = pond.center + Vec3::new(a.cos() * radial, 0.06, a.sin() * radial);
        let stone = if i % 3 == 0 {
            [0.34, 0.36, 0.34]
        } else {
            [0.24, 0.26, 0.28]
        };
        props.push_box(
            pos,
            Vec3::new(
                0.34 + 0.09 * ((i * 3) as f32).cos().abs(),
                0.13 + 0.05 * ((i * 5) as f32).sin().abs(),
                0.28 + 0.08 * ((i * 2) as f32).sin().abs(),
            ),
            Quat::from_rotation_y(a + 0.4),
            stone,
            0.84,
            0.03,
            0.0,
            material_kind::CONCRETE,
        );
    }
    props.push_ground_ring(
        pond.center + Vec3::Y * 0.055,
        r + 0.04,
        0.025,
        28,
        [0.18, 0.54, 0.58],
        0.18,
    );
}

fn demo_boss_yaw(facing_xz: [f32; 2]) -> f32 {
    let fx = if facing_xz[0].is_finite() {
        facing_xz[0]
    } else {
        0.0
    };
    let fz = if facing_xz[1].is_finite() {
        facing_xz[1]
    } else {
        -1.0
    };
    if fx * fx + fz * fz > 1e-6 {
        (-fx).atan2(-fz)
    } else {
        0.0
    }
}

fn stage_demo_boss(props: &mut FernbankWorldPropsPass, boss: HyperDemoBossVisual, time_s: f32) {
    use foreplay_sim::hyper_demo::{MonsterAttackKind, MonsterState};

    let yaw = demo_boss_yaw(boss.facing_xz);
    let base_rot = Quat::from_rotation_y(yaw);
    let fwd = base_rot * Vec3::NEG_Z;
    let right = base_rot * Vec3::X;
    let t = if time_s.is_finite() { time_s } else { 0.0 };

    if !boss.alive || boss.state == MonsterState::Defeated {
        // Collapsed obsidian ruin slabs resting quietly on the ground.
        for (offset, ext, rot_x) in [
            (
                Vec3::new(-0.5, 0.24, 0.2),
                Vec3::new(0.65, 0.24, 0.48),
                0.14_f32,
            ),
            (
                Vec3::new(0.55, 0.20, -0.3),
                Vec3::new(0.52, 0.20, 0.42),
                -0.18_f32,
            ),
            (
                Vec3::new(0.0, 0.28, -0.1),
                Vec3::new(0.42, 0.28, 0.35),
                0.22_f32,
            ),
        ] {
            props.push_box(
                boss.position + offset,
                ext,
                base_rot * Quat::from_rotation_x(rot_x),
                [0.18, 0.19, 0.22],
                0.78,
                0.15,
                0.0,
                material_kind::CONCRETE,
            );
        }
        return;
    }

    let (ring_color, ring_emissive, rune_color, mut rune_emissive) = match boss.state {
        MonsterState::Patrol => ([0.84, 0.54, 0.16], 1.1, [0.90, 0.46, 0.12], 1.4),
        MonsterState::Chasing => ([0.98, 0.58, 0.12], 1.6, [1.0, 0.52, 0.10], 2.1),
        MonsterState::Windup | MonsterState::MeleeSlam | MonsterState::Charge => {
            let pulse = 0.5 + 0.5 * (t * 14.0).sin();
            let col = if matches!(boss.state, MonsterState::MeleeSlam | MonsterState::Charge) {
                [1.0, 0.28, 0.08]
            } else {
                [1.0, 0.12, 0.10]
            };
            (col, 2.8 + 3.2 * pulse, col, 3.6 + 2.8 * pulse)
        }
        MonsterState::Staggered => {
            let pulse = 0.5 + 0.5 * (t * 18.0).sin();
            ([0.12, 0.90, 1.0], 2.7 + 2.4 * pulse, [0.16, 0.95, 1.0], 3.2)
        }
        MonsterState::Defeated => ([0.22, 0.24, 0.26], 0.0, [0.22, 0.24, 0.26], 0.0),
    };
    if boss.poise_ratio.clamp(0.0, 1.0) < 0.35 && boss.state != MonsterState::Staggered {
        rune_emissive += 0.9 * (0.5 + 0.5 * (t * 16.0).cos());
    }

    // Primary telegraph circle + forward aim chevron.
    let ring_pos = boss.position + Vec3::Y * 0.05;
    let ring_r = 2.55;
    props.push_ground_ring(ring_pos, ring_r, 0.055, 24, ring_color, ring_emissive);
    let tip = ring_pos + fwd * (ring_r + 0.55);
    let wing_l = ring_pos + fwd * (ring_r - 0.1) - right * 0.38;
    let wing_r = ring_pos + fwd * (ring_r - 0.1) + right * 0.38;
    props.push_rail(
        wing_l,
        tip,
        0.042,
        6,
        ring_color,
        0.25,
        0.2,
        ring_emissive,
        material_kind::EMISSIVE_TECH,
    );
    props.push_rail(
        wing_r,
        tip,
        0.042,
        6,
        ring_color,
        0.25,
        0.2,
        ring_emissive,
        material_kind::EMISSIVE_TECH,
    );

    if matches!(
        boss.state,
        MonsterState::Windup | MonsterState::MeleeSlam | MonsterState::Charge
    ) {
        match boss.attack {
            Some(MonsterAttackKind::Charge) => {
                for side in [-1.15_f32, 1.15_f32] {
                    let s = ring_pos + right * side + fwd * 0.6;
                    let e = s + fwd * 9.5;
                    props.push_rail(
                        s,
                        e,
                        0.04,
                        6,
                        ring_color,
                        0.2,
                        0.2,
                        ring_emissive,
                        material_kind::EMISSIVE_TECH,
                    );
                }
            }
            Some(MonsterAttackKind::MeleeSlam) => {
                let sweep_r = 2.7 + boss.telegraph_progress.clamp(0.0, 1.0) * 1.9;
                props.push_ground_ring(
                    ring_pos,
                    sweep_r,
                    0.045,
                    24,
                    [1.0, 0.38, 0.08],
                    ring_emissive * 0.9,
                );
            }
            None => {}
        }
    }

    // Articulated scaled Ruin Behemoth silhouette (~3.8 m tall armored obsidian golem).
    let hp_burn = 1.0 - boss.hp_ratio.clamp(0.0, 1.0);
    let stone_dark = [0.14 + hp_burn * 0.08, 0.15, 0.19 - hp_burn * 0.04];
    let bronze_trim = [0.56, 0.43, 0.22];
    let stride = if matches!(
        boss.state,
        MonsterState::Patrol | MonsterState::Chasing | MonsterState::Charge
    ) {
        let rate = if boss.state == MonsterState::Charge {
            11.0
        } else {
            5.2
        };
        (t * rate).sin() * 0.28
    } else {
        0.0
    };
    let lean = match boss.state {
        MonsterState::Windup => -0.26 - 0.18 * boss.telegraph_progress,
        MonsterState::MeleeSlam => 0.42,
        MonsterState::Charge => 0.32,
        MonsterState::Staggered => -0.34,
        _ => 0.04 * (t * 2.4).sin(),
    };
    let slump = if boss.state == MonsterState::Staggered {
        -0.24
    } else {
        0.0
    };
    let pelvis_center = boss.position + Vec3::Y * (1.58 + slump + 0.06 * stride.abs());
    let torso_rot = base_rot * Quat::from_rotation_x(lean);

    // Legs & heavy stone boots.
    for (side, phase) in [(-0.52_f32, 1.0_f32), (0.52_f32, -1.0_f32)] {
        let hip = boss.position + Vec3::Y * (1.42 + slump) + right * side;
        let leg_rot = base_rot * Quat::from_rotation_x(stride * phase);
        props.push_box(
            hip - Vec3::Y * 0.45,
            Vec3::new(0.26, 0.48, 0.28),
            leg_rot,
            stone_dark,
            0.72,
            0.18,
            0.0,
            material_kind::CONCRETE,
        );
        let foot = boss.position + right * side + fwd * (stride * phase * 0.45) + Vec3::Y * 0.24;
        props.push_box(
            foot,
            Vec3::new(0.30, 0.24, 0.38),
            base_rot,
            bronze_trim,
            0.38,
            0.78,
            0.0,
            material_kind::BRUSHED_STEEL,
        );
    }

    // Broad torso, horned boulder pauldrons, glowing rune core & visor head.
    let chest = pelvis_center + (torso_rot * Vec3::Y) * 0.78;
    props.push_box(
        chest,
        Vec3::new(0.86, 0.74, 0.56),
        torso_rot,
        stone_dark,
        0.68,
        0.22,
        0.0,
        material_kind::CONCRETE,
    );
    props.push_box(
        chest + (torso_rot * Vec3::NEG_Z) * 0.58,
        Vec3::new(0.26, 0.26, 0.06),
        torso_rot,
        rune_color,
        0.18,
        0.1,
        rune_emissive,
        material_kind::EMISSIVE_TECH,
    );
    for side in [-1.06_f32, 1.06_f32] {
        let pauldron = chest + (torso_rot * Vec3::new(side, 0.48, 0.0));
        props.push_box(
            pauldron,
            Vec3::new(0.42, 0.36, 0.46),
            torso_rot * Quat::from_rotation_z(-side * 0.22),
            bronze_trim,
            0.36,
            0.80,
            0.0,
            material_kind::BRUSHED_STEEL,
        );
    }
    let head = chest + (torso_rot * Vec3::Y) * 0.96;
    props.push_box(
        head,
        Vec3::new(0.34, 0.34, 0.36),
        torso_rot,
        stone_dark,
        0.64,
        0.25,
        0.0,
        material_kind::CONCRETE,
    );
    props.push_box(
        head + (torso_rot * Vec3::NEG_Z) * 0.36 + (torso_rot * Vec3::Y) * 0.04,
        Vec3::new(0.22, 0.07, 0.04),
        torso_rot,
        rune_color,
        0.15,
        0.1,
        rune_emissive * 1.2,
        material_kind::EMISSIVE_TECH,
    );

    // Arms & Great-Cleaver Stone Maul.
    let arm_raise = match boss.state {
        MonsterState::Windup => 1.35 + boss.telegraph_progress * 0.6,
        MonsterState::MeleeSlam => -0.95,
        MonsterState::Charge => 0.85,
        MonsterState::Staggered => -0.65,
        _ => -0.15 + 0.15 * (t * 3.0).sin(),
    };
    let arm_rot_r = torso_rot * Quat::from_rotation_x(-arm_raise);
    let arm_r = chest + (torso_rot * Vec3::new(1.08, 0.18, 0.0));
    let hand_r = arm_r + (arm_rot_r * Vec3::new(0.0, -0.92, -0.12));
    props.push_box(
        arm_r + (arm_rot_r * Vec3::NEG_Y) * 0.45,
        Vec3::new(0.24, 0.56, 0.24),
        arm_rot_r,
        stone_dark,
        0.7,
        0.2,
        0.0,
        material_kind::CONCRETE,
    );
    let maul_rot = arm_rot_r * Quat::from_rotation_x(0.8);
    let maul_tip = hand_r + (maul_rot * Vec3::Y) * 2.15;
    props.push_rail(
        hand_r - (maul_rot * Vec3::Y) * 0.45,
        maul_tip,
        0.075,
        8,
        bronze_trim,
        0.32,
        0.84,
        0.0,
        material_kind::BRUSHED_STEEL,
    );
    props.push_box(
        maul_tip,
        Vec3::new(0.26, 0.36, 0.46),
        maul_rot,
        rune_color,
        0.28,
        0.4,
        rune_emissive * 0.85,
        material_kind::EMISSIVE_TECH,
    );

    let arm_l = chest + (torso_rot * Vec3::new(-1.08, 0.12, 0.0));
    let arm_rot_l = torso_rot
        * Quat::from_rotation_x(if boss.state == MonsterState::Staggered {
            -0.8
        } else {
            0.22 - stride * 0.5
        });
    props.push_box(
        arm_l + (arm_rot_l * Vec3::NEG_Y) * 0.45,
        Vec3::new(0.24, 0.52, 0.24),
        arm_rot_l,
        stone_dark,
        0.7,
        0.2,
        0.0,
        material_kind::CONCRETE,
    );
}

fn stage_demo_gather_spot(
    props: &mut FernbankWorldPropsPass,
    spot: HyperDemoGatherVisual,
    time_s: f32,
) {
    use foreplay_sim::hyper_demo::GatherResourceKind;
    let ready = spot.charges_remaining > 0;
    let scale = if ready { 1.0 } else { 0.42 };
    let pulse = if ready {
        0.75 + 0.25 * (time_s * 3.2).sin()
    } else {
        0.0
    };
    let pos = spot.position;

    match spot.kind {
        GatherResourceKind::Wood => {
            let bark = if ready {
                [0.42, 0.25, 0.13]
            } else {
                [0.22, 0.18, 0.14]
            };
            props.push_cylinder(
                pos + Vec3::Y * (0.28 * scale),
                0.34 * scale,
                0.28 * scale,
                Quat::IDENTITY,
                12,
                bark,
                0.88,
                0.0,
                0.0,
                material_kind::CONCRETE,
            );
            for (dx, dz, yaw) in [(-0.42, 0.28, 0.35), (0.45, -0.22, -0.55)] {
                props.push_cylinder(
                    pos + Vec3::new(dx * scale, 0.14 * scale, dz * scale),
                    0.14 * scale,
                    0.56 * scale,
                    Quat::from_rotation_y(yaw) * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
                    10,
                    bark,
                    0.86,
                    0.0,
                    0.0,
                    material_kind::CONCRETE,
                );
            }
            if ready {
                props.push_ground_ring(
                    pos + Vec3::Y * 0.04,
                    0.88,
                    0.02,
                    16,
                    [0.85, 0.62, 0.22],
                    0.9 * pulse,
                );
            }
        }
        GatherResourceKind::Stone => {
            let rock = if ready {
                [0.46, 0.48, 0.50]
            } else {
                [0.25, 0.26, 0.28]
            };
            for (off, ext, rot_y) in [
                (Vec3::new(0.0, 0.26, 0.0), Vec3::new(0.42, 0.28, 0.36), 0.2),
                (
                    Vec3::new(0.36, 0.18, 0.24),
                    Vec3::new(0.28, 0.20, 0.26),
                    1.1,
                ),
                (
                    Vec3::new(-0.32, 0.16, -0.20),
                    Vec3::new(0.26, 0.18, 0.24),
                    -0.7,
                ),
            ] {
                props.push_box(
                    pos + off * scale,
                    ext * scale,
                    Quat::from_rotation_y(rot_y) * Quat::from_rotation_x(0.15),
                    rock,
                    0.84,
                    0.04,
                    0.0,
                    material_kind::CONCRETE,
                );
            }
            if ready {
                props.push_ground_ring(
                    pos + Vec3::Y * 0.04,
                    0.85,
                    0.02,
                    16,
                    [0.74, 0.80, 0.88],
                    0.75 * pulse,
                );
            }
        }
        GatherResourceKind::Herbs => {
            let leaf = if ready {
                [0.16, 0.68, 0.30]
            } else {
                [0.20, 0.28, 0.18]
            };
            let blossom = if ready {
                [0.95, 0.82, 0.26]
            } else {
                [0.35, 0.32, 0.22]
            };
            for i in 0..5u32 {
                let a = (i as f32 / 5.0) * std::f32::consts::TAU;
                let lean = Quat::from_rotation_y(a) * Quat::from_rotation_x(0.36);
                props.push_box(
                    pos + Vec3::new(a.cos() * 0.18, 0.22 * scale, a.sin() * 0.18),
                    Vec3::new(0.08 * scale, 0.26 * scale, 0.04 * scale),
                    lean,
                    leaf,
                    0.55,
                    0.0,
                    0.25 * pulse,
                    material_kind::GENERIC_PBR,
                );
            }
            props.push_cylinder(
                pos + Vec3::Y * (0.42 * scale),
                0.14 * scale,
                0.10 * scale,
                Quat::IDENTITY,
                10,
                blossom,
                0.32,
                0.0,
                1.3 * pulse,
                material_kind::EMISSIVE_TECH,
            );
            if ready {
                props.push_ground_ring(
                    pos + Vec3::Y * 0.04,
                    0.72,
                    0.02,
                    16,
                    [0.24, 0.90, 0.44],
                    1.1 * pulse,
                );
            }
        }
        GatherResourceKind::IronOre => {
            let basalt = [0.20, 0.21, 0.25];
            let vein = if ready {
                [0.34, 0.72, 0.92]
            } else {
                [0.24, 0.26, 0.30]
            };
            props.push_box(
                pos + Vec3::Y * (0.24 * scale),
                Vec3::new(0.46, 0.26, 0.40) * scale,
                Quat::from_rotation_y(0.4),
                basalt,
                0.78,
                0.12,
                0.0,
                material_kind::CONCRETE,
            );
            for (off, rot) in [
                (Vec3::new(-0.14, 0.48, 0.08), Quat::from_rotation_z(0.28)),
                (Vec3::new(0.18, 0.44, -0.10), Quat::from_rotation_x(-0.34)),
                (Vec3::new(0.02, 0.56, 0.02), Quat::from_rotation_z(-0.14)),
            ] {
                props.push_box(
                    pos + off * scale,
                    Vec3::new(0.10, 0.26, 0.10) * scale,
                    rot,
                    vein,
                    0.22,
                    0.85,
                    1.4 * pulse,
                    material_kind::EMISSIVE_TECH,
                );
            }
            if ready {
                props.push_ground_ring(
                    pos + Vec3::Y * 0.04,
                    0.86,
                    0.02,
                    16,
                    [0.32, 0.78, 1.0],
                    1.2 * pulse,
                );
            }
        }
    }
}

fn stage_demo_station(
    props: &mut FernbankWorldPropsPass,
    station: HyperDemoStationVisual,
    time_s: f32,
) {
    use foreplay_sim::hyper_demo::CraftingStationKind;
    let pos = station.position;
    match station.kind {
        CraftingStationKind::Workbench => {
            let timber = [0.44, 0.28, 0.16];
            let iron = [0.36, 0.38, 0.44];
            props.push_box(
                pos + Vec3::Y * 0.82,
                Vec3::new(0.82, 0.09, 0.48),
                Quat::IDENTITY,
                timber,
                0.72,
                0.02,
                0.0,
                material_kind::CONCRETE,
            );
            for (dx, dz) in [(-0.68, -0.36), (0.68, -0.36), (-0.68, 0.36), (0.68, 0.36)] {
                props.push_box(
                    pos + Vec3::new(dx, 0.38, dz),
                    Vec3::new(0.07, 0.38, 0.07),
                    Quat::IDENTITY,
                    timber,
                    0.78,
                    0.02,
                    0.0,
                    material_kind::CONCRETE,
                );
            }
            // Anvil + glowing craft lantern.
            props.push_box(
                pos + Vec3::new(-0.26, 1.02, 0.0),
                Vec3::new(0.24, 0.12, 0.14),
                Quat::IDENTITY,
                iron,
                0.30,
                0.88,
                0.0,
                material_kind::BRUSHED_STEEL,
            );
            props.push_box(
                pos + Vec3::new(0.45, 1.06, -0.18),
                Vec3::new(0.11, 0.16, 0.11),
                Quat::IDENTITY,
                [1.0, 0.74, 0.24],
                0.18,
                0.1,
                2.2,
                material_kind::EMISSIVE_TECH,
            );
            props.push_ground_ring(
                pos + Vec3::Y * 0.04,
                1.15,
                0.024,
                20,
                [0.95, 0.72, 0.24],
                1.1,
            );
        }
        CraftingStationKind::Campfire => {
            for i in 0..8u32 {
                let a = (i as f32 / 8.0) * std::f32::consts::TAU;
                props.push_box(
                    pos + Vec3::new(a.cos() * 0.56, 0.09, a.sin() * 0.56),
                    Vec3::new(0.14, 0.09, 0.12),
                    Quat::from_rotation_y(a),
                    [0.30, 0.31, 0.34],
                    0.85,
                    0.04,
                    0.0,
                    material_kind::CONCRETE,
                );
            }
            for yaw in [0.4_f32, -0.4_f32, 1.5_f32] {
                props.push_cylinder(
                    pos + Vec3::Y * 0.12,
                    0.075,
                    0.42,
                    Quat::from_rotation_y(yaw)
                        * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2 - 0.18),
                    8,
                    [0.24, 0.15, 0.09],
                    0.90,
                    0.0,
                    0.0,
                    material_kind::CONCRETE,
                );
            }
            let flicker = 0.85 + 0.25 * (time_s * 11.0).sin();
            props.push_cylinder(
                pos + Vec3::Y * 0.08,
                0.34,
                0.05,
                Quat::IDENTITY,
                12,
                [1.0, 0.36, 0.08],
                0.3,
                0.0,
                2.4 * flicker,
                material_kind::EMISSIVE_TECH,
            );
            props.push_box(
                pos + Vec3::Y * (0.34 * flicker),
                Vec3::new(0.14, 0.24 * flicker, 0.14),
                Quat::from_rotation_y(time_s * 1.8),
                [1.0, 0.72, 0.18],
                0.2,
                0.0,
                3.6 * flicker,
                material_kind::EMISSIVE_TECH,
            );
            props.push_ground_ring(
                pos + Vec3::Y * 0.04,
                0.78,
                0.02,
                16,
                [1.0, 0.56, 0.16],
                1.2 * flicker,
            );
        }
    }
}

fn stage_demo_arrow(props: &mut FernbankWorldPropsPass, arrow: HyperDemoArrowVisual) {
    let dir = if arrow.velocity.length_squared() > 1e-4 {
        arrow.velocity.normalize()
    } else {
        Vec3::Z
    };
    let tail = arrow.position - dir * 0.42;
    let tip = arrow.position + dir * 0.42;
    props.push_rail(
        tail,
        tip,
        0.024,
        6,
        [0.78, 0.62, 0.34],
        0.48,
        0.1,
        0.0,
        material_kind::CONCRETE,
    );
    props.push_box(
        tip,
        Vec3::new(0.045, 0.045, 0.09),
        Quat::from_rotation_arc(Vec3::Z, dir),
        [0.86, 0.92, 1.0],
        0.2,
        0.85,
        1.6,
        material_kind::EMISSIVE_TECH,
    );
}

fn stage_demo_loot(props: &mut FernbankWorldPropsPass, loot: HyperDemoLootVisual, time_s: f32) {
    let bob = 0.08 * (time_s * 2.6).sin();
    let base = loot.position + Vec3::Y * (0.28 + bob);
    let rot = Quat::from_rotation_y(time_s * 0.8);
    props.push_box(
        base,
        Vec3::new(0.38, 0.22, 0.26),
        rot,
        [0.36, 0.24, 0.14],
        0.48,
        0.3,
        0.0,
        material_kind::CONCRETE,
    );
    props.push_box(
        base + Vec3::Y * 0.18,
        Vec3::new(0.40, 0.07, 0.28),
        rot,
        [0.92, 0.74, 0.24],
        0.24,
        0.88,
        1.4,
        material_kind::EMISSIVE_TECH,
    );
    props.push_cylinder(
        loot.position + Vec3::Y * 1.4,
        0.04,
        1.15,
        Quat::IDENTITY,
        10,
        [1.0, 0.86, 0.34],
        0.2,
        0.1,
        2.8,
        material_kind::EMISSIVE_TECH,
    );
    props.push_ground_ring(
        loot.position + Vec3::Y * 0.05,
        1.05,
        0.03,
        20,
        [1.0, 0.84, 0.28],
        2.2,
    );
}

#[cfg(test)]
mod tests {
    use super::{
        append_fernbank_fluid_flux_lagoon_palms, blend_smooth_fov,
        fernbank_fluid_flux_boat_placements, fernbank_fluid_flux_waterfall_rock_placements,
        fernbank_fluid_particle_emitters, fernbank_muzzle_ray,
    };
    use crate::fernbank_world_population::is_road_or_track_corridor;
    use crate::fernbank_world_props::{CookedMeshId, FernbankWorldPropsPass};
    use crate::showcase_draw::look_at;
    use bevy_math::{Mat4, Vec3, proj};
    use foreplay_render::fluid_particles_gpu::{
        FluidParticleKind, FluidParticlesConfig, FluidParticlesGpu,
    };
    use wgpu::*;

    #[test]
    fn fernbank_muzzle_ray_is_normalized_and_forward_offset() {
        let eye = Vec3::new(0.0, 1.7, 5.0);
        let look = Vec3::new(0.0, 1.7, -5.0);
        let player = Vec3::new(0.0, 0.0, 5.0);
        let (origin_1p, dir_1p) = fernbank_muzzle_ray(eye, look, player, true);
        assert!((dir_1p.length() - 1.0).abs() < 1e-5);
        assert!(origin_1p.z < eye.z, "1P muzzle should sit forward of eye");
        let (origin_3p, dir_3p) = fernbank_muzzle_ray(eye, look, player, false);
        assert!((dir_3p.length() - 1.0).abs() < 1e-5);
        assert!(origin_3p.y > player.y + 1.0);
    }

    #[test]
    fn fernbank_fluid_flux_placements_and_emitters_cover_waterfall_and_lagoon() {
        let rocks = fernbank_fluid_flux_waterfall_rock_placements();
        assert!(
            rocks.len() >= 25,
            "expected crest, ledge & plunge-pool rocks"
        );

        let mut saw_rock1 = false;
        let mut saw_rock2 = false;
        let mut saw_river = false;
        let mut saw_crest = false;
        let mut saw_mid = false;
        let mut saw_plunge = false;
        let overlook_stand = Vec3::new(143.0, 36.0, -98.0);

        let site = crate::fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook();
        let lip = Vec3::from_array(site.cliff_lip_pos);
        let outward = Vec3::from_array(site.outward_dir);
        let lateral_right = Vec3::from_array(site.lateral_right());

        for (cid, mat, _tint) in &rocks {
            assert!(mat.is_finite(), "rock transform must be finite");
            let pos = mat.w_axis.truncate();
            let sx = mat.x_axis.truncate().length();
            let sy = mat.y_axis.truncate().length();
            let sz = mat.z_axis.truncate().length();
            assert!((sx - sy).abs() < 1e-3 && (sy - sz).abs() < 1e-3 && sx >= 1.5);
            assert!(
                pos.distance(overlook_stand) > 6.0,
                "rock at {pos:?} must not obstruct overlook stand"
            );
            let rel = (pos - lip).with_y(0.0);
            let u_local = rel.dot(lateral_right);
            let w_local = rel.dot(outward);
            let on_overlook_terrace =
                (4.7..=10.5).contains(&u_local) && (-13.5..=-6.75).contains(&w_local);
            let on_launch_spur =
                (7.4..=10.5).contains(&u_local) && (-6.75..=-0.30).contains(&w_local);
            assert!(
                !on_overlook_terrace && !on_launch_spur,
                "rock at (u={u_local:.2}, w={w_local:.2}) must stay clear of overlook terrace & launch spur"
            );
            match cid {
                CookedMeshId::FluidFluxRevealRock1 => saw_rock1 = true,
                CookedMeshId::FluidFluxRevealRock2 => saw_rock2 = true,
                CookedMeshId::FluidFluxRiverRock => saw_river = true,
                _ => panic!("unexpected mesh id in waterfall rock list: {cid:?}"),
            }
            if pos.y > 34.0 {
                saw_crest = true;
            } else if pos.y > 10.0 {
                saw_mid = true;
            } else {
                saw_plunge = true;
            }
        }
        assert!(saw_rock1 && saw_rock2 && saw_river);
        assert!(saw_crest && saw_mid && saw_plunge);

        let boats_t0 = fernbank_fluid_flux_boat_placements(-0.08, 0.0);
        let boats_t1 = fernbank_fluid_flux_boat_placements(-0.08, 1.2);
        assert_eq!(boats_t0.len(), 3);
        for ((m0, _), (m1, _)) in boats_t0.iter().zip(&boats_t1) {
            assert!(m0.is_finite() && m1.is_finite());
            assert!((m0.w_axis.y - (-0.08)).abs() < 0.25);
            assert!(
                (m0.w_axis.y - m1.w_axis.y).abs() > 1e-4,
                "boats must heave over time"
            );
        }

        let mut palms = Vec::new();
        append_fernbank_fluid_flux_lagoon_palms(&mut palms, -0.08, |_x, _z| 1.45);
        assert!(!palms.is_empty());
        for (cid, mat, _tint) in &palms {
            assert_eq!(*cid, CookedMeshId::FluidFluxPalm);
            assert!(mat.is_finite());
            let p = mat.w_axis.truncate();
            assert!(p.y >= -0.08 + 0.25);
            assert!(!is_road_or_track_corridor(p.x, p.z));
        }

        let emitters = fernbank_fluid_particle_emitters(-0.08);
        let has_kind = |target: FluidParticleKind| {
            let code = target as u32;
            emitters
                .iter()
                .any(|e| e.flags[1] == code || e.flags[2] == code)
        };
        assert!(has_kind(FluidParticleKind::WaterfallMist));
        assert!(has_kind(FluidParticleKind::PlungeSpray));
        assert!(has_kind(FluidParticleKind::SurfFoam));
        assert!(has_kind(FluidParticleKind::WadeSplash));
    }

    #[test]
    fn fernbank_fluid_particles_hdr_indirect_draw_validates_on_metal() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank FluidParticles HDR validation device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let emitters = fernbank_fluid_particle_emitters(-0.08);
        let cfg = FluidParticlesConfig {
            particle_count: 8_192,
            water_level_y: -0.08,
            ..Default::default()
        };
        let mut fp = FluidParticlesGpu::new(&device, cfg, &emitters);
        fp.init_render_pipeline(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        );
        assert!(fp.has_render_pipeline());

        let mut props = FernbankWorldPropsPass::new(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )
        .expect("props pass should compile");
        let ff_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/fernbank/props");
        if ff_dir.is_dir() {
            props.load_cooked_props_from_dir(&device, &ff_dir);
            for (cid, model, tint) in fernbank_fluid_flux_waterfall_rock_placements() {
                props.push_cooked_instance(cid, model, tint, None);
            }
            for (model, tint) in fernbank_fluid_flux_boat_placements(-0.08, 0.5) {
                props.push_cooked_instance(CookedMeshId::FluidFluxBoat, model, tint, None);
            }
        }
        props.push_waterfall_quad(
            Vec3::new(140.0, 36.0, -88.0),
            Vec3::new(144.0, 36.0, -88.0),
            Vec3::new(144.0, 2.5, -78.0),
            Vec3::new(140.0, 2.5, -78.0),
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            0.8,
            0.9,
        );

        let color_view = device
            .create_texture(&TextureDescriptor {
                label: Some("Fernbank fluid particles test HDR color"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let depth_view = device
            .create_texture(&TextureDescriptor {
                label: Some("Fernbank fluid particles test depth"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Depth32Float,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let eye = Vec3::new(143.0, 37.5, -98.0);
        let look = Vec3::new(148.72, 12.0, -78.56);
        let orientation = look_at(Vec3::ZERO, look - eye);
        let clip = proj::perspective(60.0_f32.to_radians(), 1.0, 0.065, 2250.0)
            * orientation
            * Mat4::from_translation(-eye);
        let cam_right = orientation.row(0).truncate().normalize().to_array();
        let cam_up = orientation.row(1).truncate().normalize().to_array();
        let sun_dir = Vec3::new(0.45, 0.80, 0.39).normalize().to_array();

        let guard = device.push_error_scope(ErrorFilter::Validation);
        fp.upload_uniforms(&queue, 1.0 / 60.0);
        let mut encoder = device.create_command_encoder(&Default::default());
        fp.encode_step(&mut encoder);
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Fernbank HDR translucent + FluidParticles test pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            props.upload_and_draw(
                &device,
                &queue,
                &mut pass,
                clip,
                eye,
                Vec3::from_array(sun_dir),
                0.5,
                0.0,
            );
            fp.encode_draw(
                &mut pass,
                &queue,
                clip.to_cols_array_2d(),
                cam_right,
                cam_up,
                sun_dir,
                TextureFormat::Rgba16Float,
                TextureFormat::Depth32Float,
            );
        }
        queue.submit([encoder.finish()]);
        let _ = device.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "FluidParticlesGpu HDR encode_draw + FluidFlux props must validate cleanly on Metal"
        );
    }

    #[test]
    fn smooth_fov_glides_over_about_200ms_and_snaps_on_first_frame() {
        // First frame initializes directly to target with no ramp.
        assert_eq!(blend_smooth_fov(None, 90.0, 0.016), 90.0);

        // Zero dt holds current FOV steady.
        assert_eq!(blend_smooth_fov(Some(90.0), 102.0, 0.0), 90.0);

        // Stepping 12 frames at 60 fps (~0.20 s) glides monotonically and reaches >95% of target.
        let mut fov = 90.0_f32;
        for _ in 0..12 {
            let next = blend_smooth_fov(Some(fov), 102.0, 1.0 / 60.0);
            assert!(next > fov && next <= 102.0);
            fov = next;
        }
        assert!(
            fov > 101.3 && fov <= 102.0,
            "expected >95% convergence after ~0.2 s, got {fov}"
        );

        // Continuing a few more frames snaps cleanly onto the exact target.
        for _ in 0..15 {
            fov = blend_smooth_fov(Some(fov), 102.0, 1.0 / 60.0);
        }
        assert_eq!(fov, 102.0);
    }

    #[test]
    fn fernbank_causal_field_pass_dispatches_over_4096_splats_and_relightable_clusters_on_gpu() {
        use super::{CausalFieldBackend, FernbankCausalFieldPass};
        use foreplay_player::{MegawaveCausalEvent, MegawaveWorldRuntime};
        use foreplay_render::PerspectiveCamera3D;
        use foreplay_render::gaussian_causal_splats::CausalMaterialKind;

        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank CausalField GPU validation device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let mut pass_state = FernbankCausalFieldPass::new(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )
        .expect("FernbankCausalFieldPass initializes");

        assert!(
            matches!(pass_state.backend, CausalFieldBackend::GpuStorage(_)),
            "Desktop/Metal adapter must select GpuStorage backend"
        );

        // Spawn 5,120 dynamic 4D causal splats (> 4,096 and well past old 192 cap)
        const TEST_SPLATS: usize = 5_120;
        for i in 0..TEST_SPLATS {
            let angle = (i as f32) * 0.05;
            let r = 2.0 + (i % 32) as f32 * 0.25;
            pass_state.spawn(
                Vec3::new(angle.cos() * r, 2.5 + (i % 7) as f32 * 0.2, angle.sin() * r),
                Vec3::new(-angle.sin() * 1.5, 0.4, angle.cos() * 1.5),
                Vec3::splat(0.18),
                [0.45, 0.72, 0.95],
                0.78,
                CausalMaterialKind::WaterMist,
                0.85,
                0.35,
                3.0,
            );
        }
        assert_eq!(
            pass_state.active_count(),
            TEST_SPLATS,
            "all 5,120 splats must stay alive without 192-splat ring eviction"
        );
        assert!(pass_state.capacity >= TEST_SPLATS);

        // Couple live MegawaveWorldRuntime cluster deltas + RelightableCausalSplat48 (KHR_spz)
        let origin = Vec3::new(0.0, 2.0, 0.0);
        let mut mw = MegawaveWorldRuntime::new(None, 0xCA05_A101, origin)
            .expect("MegawaveWorldRuntime initializes");
        mw.enqueue_event(MegawaveCausalEvent::Rain {
            center: origin,
            radius_m: 3.0,
            intensity: 0.9,
        });
        mw.enqueue_event(MegawaveCausalEvent::TireRut {
            center: origin + Vec3::new(-2.0, 0.0, 0.0),
            velocity: Vec3::new(8.5, 0.0, 1.0),
            load_n: 4_500.0,
            area_m2: 0.045,
        });
        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 4.5, 10.0), 60.0, 1.0);
        cam.near = 0.065;
        cam.far = 2250.0;
        cam.look_at(origin, Vec3::Y);
        let _ = mw
            .step(None, 1.0 / 60.0, &[], &cam)
            .expect("MegawaveWorldRuntime step succeeds");

        let cards = mw.continuum.palette.gpu_cards();
        let relight_u = mw.build_relight_uniforms(cam.position, Vec3::new(0.45, 0.80, 0.39));
        pass_state.set_relightable_clusters(
            &device,
            &queue,
            &mw.relight_splats,
            &mw.cluster_bindings,
            &mw.cluster_deltas,
            &cards,
            relight_u,
        );
        pass_state.trigger_shockwave(origin, 1.0, 16.0, 3.0, 20.0);
        pass_state.update_field(origin, 4.5, Vec3::new(3.5, 0.2, 1.0));

        let color_tex = device.create_texture(&TextureDescriptor {
            label: Some("Fernbank causal test Rgba16Float color"),
            size: Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());
        let depth_view = device
            .create_texture(&TextureDescriptor {
                label: Some("Fernbank causal test Depth32Float"),
                size: Extent3d {
                    width: 128,
                    height: 128,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Depth32Float,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let guard = device.push_error_scope(ErrorFilter::Validation);
        for frame in 0..2_u32 {
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                // Clear depth to 1.0 (far)
                let _clear_pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Clear depth"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::BLACK),
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            pass_state.prepare_gpu(
                &device,
                &queue,
                &mut encoder,
                &depth_view,
                [128, 128],
                &cam,
                (frame as f64) * (1.0 / 60.0),
            );
            {
                let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Fernbank causal composite pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass_state.draw_composite(
                    &device,
                    &queue,
                    &mut rpass,
                    cam.view_projection_matrix(),
                    cam.position,
                );
            }
            queue.submit([encoder.finish()]);
        }

        let _ = device.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "FernbankCausalFieldPass GPU LSD-radix + VisBuffer + RelightableCausalSplat48 must validate cleanly"
        );
        if let CausalFieldBackend::GpuStorage(gpu) = &pass_state.backend {
            assert!(
                gpu.encoded_causal,
                "must dispatch CausalGaussianSplatPipeline"
            );
            assert!(
                gpu.encoded_relight,
                "must dispatch RelightableCausalSplatPipeline"
            );
            assert_eq!(gpu.relight_count as usize, mw.relight_splats.len());
            assert!(gpu.gpu_capacity >= TEST_SPLATS);
        }
    }

    #[test]
    fn coalesce_contiguous_runs_merges_and_dedups_safely() {
        // Sequential wrap-around + duplicates: [5, 6, 7, 0, 1, 2, 1, 6, 12]
        let mut idxs = vec![5, 6, 7, 0, 1, 2, 1, 6, 12];
        let mut runs = Vec::new();
        super::FernbankCausalFieldPass::coalesce_contiguous_runs(&mut idxs, |s, e| runs.push((s, e)));
        assert_eq!(runs, vec![(0, 3), (5, 8), (12, 13)]);

        // 256 contiguous spawns collapse to a single span (4 queue.write_buffer vs 1,024).
        let mut burst: Vec<usize> = (10..266).rev().collect();
        let mut burst_runs = Vec::new();
        super::FernbankCausalFieldPass::coalesce_contiguous_runs(&mut burst, |s, e| {
            burst_runs.push((s, e))
        });
        assert_eq!(burst_runs, vec![(10, 266)]);
    }

    #[test]
    fn extra_prop_srgb_lut_and_last_submesh_staging_match_reference() {
        for v in 0..=255u8 {
            let expected = (f32::from(v) / 255.0).powf(2.2);
            assert_eq!(super::srgb_byte_to_linear(v).to_bits(), expected.to_bits());
        }

        // Surviving triangle uses vertex 0 (submesh 0); dropped triangle shares vertex 0
        // (submesh 1). Last-submesh-wins must attribute vertex 0 to submesh 1, while submesh 2
        // (zero surviving vertices) must never be queued for texture decode.
        // Budget for CoastalFern is 60; build 61 triangles so stride=2 drops odd triangles:
        // - tri 0 (even, kept) uses vertex 0 (submesh 0 -> "sub1.png")
        // - tri 1 (odd, dropped) shares vertex 0 (submesh 1 -> "sub2.png"): last-submesh-wins!
        // - tri 3 (odd, dropped) alone uses vertex 4..=6 (submesh 2 -> "unused.png"): never queued!
        let mut positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        positions.extend([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]]);
        let mut indices = vec![0u32, 1, 2, 0, 2, 3];
        // Pad with 58 even-kept/odd-dropped filler tris on [1, 2, 3], putting odd tri 3 on [4, 5, 6].
        indices.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        for _ in 4..61 {
            indices.extend_from_slice(&[1, 2, 3]);
        }
        let mesh = crate::fernbank_world_props::CookedPropMesh {
            positions,
            normals: vec![[0.0, 1.0, 0.0]; 7],
            uvs: vec![[0.25, 0.5]; 7],
            indices,
            submeshes: vec![
                crate::fernbank_world_props::CookedPropSubmesh { material_id: 1, index_range: 0..3 },
                crate::fernbank_world_props::CookedPropSubmesh { material_id: 2, index_range: 3..6 },
                crate::fernbank_world_props::CookedPropSubmesh { material_id: 3, index_range: 9..12 },
            ],
            colors: vec![[1.0; 3]; 7],
            roughness: vec![0.5; 7],
            metallic: vec![0.0; 7],
            emissive: vec![1.0; 7],
            material_kinds: vec![0.0; 7],
            aabb_min: [0.0, 0.0, 0.0],
            aabb_max: [2.0, 2.0, 3.0],
        };
        let mut mats = std::collections::HashMap::new();
        mats.insert(1, super::ExtraPropMaterialEntry { tint: [0.1, 0.2, 0.3], metallic: 0.1, roughness: 0.2, albedo_png: Some("sub1.png".into()) });
        mats.insert(2, super::ExtraPropMaterialEntry { tint: [0.4, 0.5, 0.6], metallic: 0.7, roughness: 0.8, albedo_png: Some("sub2.png".into()) });
        mats.insert(3, super::ExtraPropMaterialEntry { tint: [0.9, 0.9, 0.9], metallic: 0.3, roughness: 0.4, albedo_png: Some("unused.png".into()) });
        let mut jobs = std::collections::HashMap::new();
        let out = super::stage_decimated_extra_prop(
            super::CookedPropKind::CoastalFern,
            mesh,
            &mats,
            0,
            &mut jobs,
        );
        assert_eq!(out.indices.len() / 3, 31);
        assert_eq!(out.roughness[0], 0.8);
        assert_eq!(out.metallic[0], 0.7);
        assert_eq!(out.colors[0], [0.4, 0.5, 0.6]);
        assert_eq!(out.emissive[0], 0.0);
        // Vertex 1 stays owned by submesh 0 ("sub1.png"), while vertex 0 & 2 move to submesh 1
        // ("sub2.png") even though tri 1 was dropped; submesh 2 ("unused.png") has 0 survivors.
        assert_eq!(
            jobs.get("sub1.png").map(|v| v.iter().map(|s| s.vert_idx).collect::<Vec<_>>()),
            Some(vec![1])
        );
        let mut sub2_verts: Vec<u32> = jobs["sub2.png"].iter().map(|s| s.vert_idx).collect();
        sub2_verts.sort_unstable();
        assert_eq!(sub2_verts, vec![0, 2, 3]);
        assert!(!jobs.contains_key("unused.png"));
    }

    #[test]
    fn extra_cooked_props_skip_unused_submeshes_and_load_real_archive() {
        let props_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/fernbank/props");
        let real_dir = if props_dir.is_dir() {
            props_dir
        } else {
            let alt = std::path::PathBuf::from(
                "/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/port_mounts/fernbank/props",
            );
            if !alt.is_dir() {
                return;
            }
            alt
        };
        let t0 = std::time::Instant::now();
        let loaded = super::load_extra_cooked_meshes_uncached(&real_dir);
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(loaded.len(), 26, "expected all 26 extra props loaded");
        for (&kind, mesh) in &loaded {
            assert!(
                mesh.indices.len() / 3 <= super::extra_prop_tri_budget(kind) + 1,
                "{kind:?} exceeded budget"
            );
            assert!(mesh.positions.iter().all(|p| p.iter().all(|v| v.is_finite())));
            assert!(mesh.normals.iter().all(|n| n.iter().all(|v| v.is_finite())));
            assert!(mesh.colors.iter().all(|c| c.iter().all(|v| v.is_finite() && (0.0..=2.0).contains(v))));
        }
        eprintln!("[extra_props] loaded {} props in {dt_ms:.1} ms", loaded.len());
    }
}
