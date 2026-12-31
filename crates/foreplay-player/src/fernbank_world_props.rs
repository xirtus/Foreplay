// SPDX-License-Identifier: MPL-2.0
//! Live 3D GPU World Props, Translucent Waterfall Curtain, Deformable Vehicles & Arena Renderer.
//!
//! Dual-pipeline Apple Silicon Metal / `wgpu 30` 3D mesh render pass for Fernbank (`--fernbank`),
//! rendering all dynamic 3D world geometry directly into Fernbank's `Rgba16Float` HDR (or sRGB/UNORM)
//! color attachment + `Depth32Float` scene buffer:
//!
//! 1. **Opaque PBR Pipeline (`opaque_pipe`)** — `Depth32Float` write/test:
//!    - CitySample deformable vehicle chassis, wheels, headlights/taillights, flying detached debris.
//!    - Concrete crash barriers & stunt ramps.
//!    - Voyager steel targets, tactical cover walls, and hovering drones.
//!    - X-Tricky snow kickers & carved snow berms.
//!    - Skate3 brushed-steel grind rails, UBER emissive rails, and quarter-pipes.
//!    - Shaded with height-correlated Smith-GGX sun specular, clearcoat car-paint lobe, brushed steel
//!      anisotropy, snow-crystal glints, sky hemisphere bounce, Fresnel rim, HDR emissive bloom cores,
//!      and height-fog aerial perspective.
//!
//! 2. **Translucent Animated Waterfall Curtain Pipeline (`waterfall_pipe`)** — alpha-blended,
//!    `Depth32Float` read-only depth test, double-sided:
//!    - Renders the real 3D curved ballistic waterfall sheet pouring over the Fernbank cliff.
//!    - Multi-layer scrolling vertical whitewater foam streaks, normal-perturbed sunlit specular
//!      sparkles, backlit emerald-turquoise subsurface scattering, aerated plunge-pool mist fade,
//!      and `KeyY` Mountain Flood Surge velocity & boil amplification.
//!
//! Strictly `MPL-2.0` and zero per-frame GPU buffer reallocation once warmed up.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use bevy_math::{Mat3, Mat4, Quat, Vec3};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

/// Maximum triangle budget per cooked `.fpa`/`.fpm` prop mesh before uniform stride decimation.
pub const MAX_COOKED_TRIS: usize = 30_000;
/// Maximum vertex count accepted in an `FPSKIN01` header.
const FPSKIN01_MAX_VERTS: usize = 1_000_000;
/// Maximum index count accepted in an `FPSKIN01` header.
const FPSKIN01_MAX_INDICES: usize = 6_000_000;
/// `FPSKIN01` vertex stride in bytes (`pos3 + norm3 + uv2 + 8*u32 influences`).
const FPSKIN01_STRIDE: usize = 64;
/// Maximum vertex count accepted in an `FPUE5MSH` `.fpm` header.
const FPM_MAX_VERTS: usize = 10_000_000;
/// Maximum index count accepted in an `FPUE5MSH` `.fpm` header.
const FPM_MAX_INDICES: usize = 30_000_000;
/// Maximum section count accepted in an `FPUE5MSH` `.fpm` header.
const FPM_MAX_SECTIONS: usize = 65_536;
/// `FPUE5MSH` vertex stride in bytes (`pos3 + norm3 + uv2` as `f32`).
const FPM_STRIDE: usize = 32;
/// Initial capacity of the per-frame dynamic cooked-instance uniform buffer.
const INITIAL_COOKED_INST_CAPACITY: usize = 64;

/// Initial GPU vertex buffer capacity for opaque world props (4,096 vertices = 256 KiB).
pub const INITIAL_OPAQUE_VERTEX_CAPACITY: usize = 4096;
/// Initial GPU vertex buffer capacity for translucent waterfall geometry (1,024 vertices = 64 KiB).
pub const INITIAL_WATERFALL_VERTEX_CAPACITY: usize = 1024;

/// 3D articulated enemy archetypes supported by [`FernbankWorldPropsPass::push_articulated_enemy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EnemyModelArchetype {
    BanditRaider,
    ShieldSentinel,
    WildWolf,
    CoastalStalker,
}

/// Combat telegraph & animation state for [`FernbankWorldPropsPass::push_articulated_enemy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EnemyTelegraphState {
    Patrol,
    Windup,
    Staggered,
    Defeated,
}

/// Ocean wildlife species for [`FernbankWorldPropsPass::push_dolphin_or_fish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OceanWildlifeKind {
    Dolphin,
    ReefFish,
}

/// All 5 Voyager FPS weapon archetypes for [`FernbankWorldPropsPass::push_voyager_1p_viewmodel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoyagerWeaponModelKind {
    Carbine,
    MarksmanDmr,
    TacticalShotgun,
    SubmachineGun,
    Sidearm,
}

/// All 5 Voyager tactical optics for [`FernbankWorldPropsPass::push_voyager_1p_viewmodel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoyagerOpticModelKind {
    IronSights,
    RedDot,
    Holographic,
    Acog4x,
    Sniper8x,
}

#[derive(Debug, Clone, Copy)]
struct VoyagerWeaponGeometrySpec {
    receiver_half: Vec3,
    receiver_color: [f32; 3],
    accent_color: [f32; 3],
    handguard_len: f32,
    barrel_len: f32,
    barrel_radius: f32,
    muzzle_len: f32,
    muzzle_radius: f32,
    mag_len: f32,
    has_stock: bool,
}

impl VoyagerWeaponGeometrySpec {
    #[inline]
    fn for_kind(kind: VoyagerWeaponModelKind) -> Self {
        match kind {
            VoyagerWeaponModelKind::Carbine => Self {
                receiver_half: Vec3::new(0.022, 0.032, 0.095),
                receiver_color: [0.22, 0.23, 0.25],
                accent_color: [0.42, 0.36, 0.28],
                handguard_len: 0.145,
                barrel_len: 0.095,
                barrel_radius: 0.009,
                muzzle_len: 0.038,
                muzzle_radius: 0.013,
                mag_len: 0.115,
                has_stock: true,
            },
            VoyagerWeaponModelKind::MarksmanDmr => Self {
                receiver_half: Vec3::new(0.023, 0.034, 0.115),
                receiver_color: [0.19, 0.22, 0.20],
                accent_color: [0.26, 0.30, 0.25],
                handguard_len: 0.195,
                barrel_len: 0.165,
                barrel_radius: 0.010,
                muzzle_len: 0.052,
                muzzle_radius: 0.015,
                mag_len: 0.095,
                has_stock: true,
            },
            VoyagerWeaponModelKind::TacticalShotgun => Self {
                receiver_half: Vec3::new(0.026, 0.036, 0.105),
                receiver_color: [0.20, 0.21, 0.23],
                accent_color: [0.14, 0.14, 0.15],
                handguard_len: 0.155,
                barrel_len: 0.140,
                barrel_radius: 0.013,
                muzzle_len: 0.032,
                muzzle_radius: 0.016,
                mag_len: 0.0,
                has_stock: true,
            },
            VoyagerWeaponModelKind::SubmachineGun => Self {
                receiver_half: Vec3::new(0.021, 0.031, 0.082),
                receiver_color: [0.15, 0.16, 0.18],
                accent_color: [0.24, 0.25, 0.28],
                handguard_len: 0.088,
                barrel_len: 0.048,
                barrel_radius: 0.0085,
                muzzle_len: 0.095,
                muzzle_radius: 0.017,
                mag_len: 0.125,
                has_stock: true,
            },
            VoyagerWeaponModelKind::Sidearm => Self {
                receiver_half: Vec3::new(0.016, 0.022, 0.072),
                receiver_color: [0.22, 0.24, 0.27],
                accent_color: [0.12, 0.13, 0.14],
                handguard_len: 0.0,
                barrel_len: 0.028,
                barrel_radius: 0.008,
                muzzle_len: 0.085,
                muzzle_radius: 0.014,
                mag_len: 0.0,
                has_stock: false,
            },
        }
    }
}

/// Material kind discriminants packed into [`PropVertex::metal_emissive`]`[2]`.
pub mod material_kind {
    /// Standard Cook-Torrance GGX PBR surface (general props, wood, plastic, painted metal).
    pub const GENERIC_PBR: f32 = 0.0;
    /// CitySample deformable vehicle chassis: dual-lobe clearcoat + subtle metallic flake sparkle.
    pub const CAR_PAINT: f32 = 1.0;
    /// Vehicle wheel rubber with procedural tread rib modulation and dusty sidewall sheen.
    pub const TIRE_RUBBER: f32 = 2.0;
    /// Concrete crash barriers, stunt ramps & foundations with aggregate micro-grain and edge grime.
    pub const CONCRETE: f32 = 3.0;
    /// Voyager steel targets & Skate3 grind rails with directional brushed-metal streaks.
    pub const BRUSHED_STEEL: f32 = 4.0;
    /// X-Tricky snow kickers & carved snow berms with cool blue shadow fill & crystal sparkles.
    pub const SNOW_PACK: f32 = 5.0;
    /// Voyager drone cores, headlights, taillights & UBER rails with pulsing HDR bloom emission.
    pub const EMISSIVE_TECH: f32 = 6.0;
    /// Translucent ballistic waterfall curtain sheet rendered by `waterfall_pipe`.
    pub const WATERFALL: f32 = 7.0;
    /// Procedural Voronoi fractured volcanic basalt & mossy river stone (for `.fpm` & gorge rocks).
    pub const BASALT_ROCK: f32 = 8.0;
}

/// Curated Fernbank cooked `FPSKIN01` `.fpa` and FluidFlux `FPUE5MSH` `.fpm` prop identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CookedMeshId {
    VehicleChallenger,
    VehicleBmw1m,
    VehicleGuntruck,
    WeaponUrgiCarbine,
    WeaponSniperRifle,
    WeaponBenelliShotgun,
    WeaponMp7Smg,
    WeaponPaintballCarbine,
    VoyagerNighthawkDrone,
    WildlifeHammerheadShark,
    WildlifeSeaTurtle,
    SportSnowboard,
    SportSkateboard,
    CoastalYacht,
    CoastalBuoy,
    FluidFluxRevealRock1,
    FluidFluxRevealRock2,
    FluidFluxRiverRock,
    FluidFluxBoat,
    FluidFluxPalm,
}

impl CookedMeshId {
    /// All 20 curated Fernbank `.fpa` and FluidFlux `.fpm` cooked meshes.
    pub const ALL: [Self; 20] = [
        Self::VehicleChallenger,
        Self::VehicleBmw1m,
        Self::VehicleGuntruck,
        Self::WeaponUrgiCarbine,
        Self::WeaponSniperRifle,
        Self::WeaponBenelliShotgun,
        Self::WeaponMp7Smg,
        Self::WeaponPaintballCarbine,
        Self::VoyagerNighthawkDrone,
        Self::WildlifeHammerheadShark,
        Self::WildlifeSeaTurtle,
        Self::SportSnowboard,
        Self::SportSkateboard,
        Self::CoastalYacht,
        Self::CoastalBuoy,
        Self::FluidFluxRevealRock1,
        Self::FluidFluxRevealRock2,
        Self::FluidFluxRiverRock,
        Self::FluidFluxBoat,
        Self::FluidFluxPalm,
    ];

    /// Filename inside `port_mounts/fernbank/props/` or `port_mounts/port-archives/fluid-flux/scene/meshes/`.
    #[must_use]
    pub const fn filename(self) -> &'static str {
        match self {
            Self::VehicleChallenger => "city_dodge_challenger.fpa",
            Self::VehicleBmw1m => "city_bmw1m.fpa",
            Self::VehicleGuntruck => "city_guntruck.fpa",
            Self::WeaponUrgiCarbine => "voyager_urgi_carbine.fpa",
            Self::WeaponSniperRifle => "voyager_sniper_rifle.fpa",
            Self::WeaponBenelliShotgun => "voyager_benelli_shotgun.fpa",
            Self::WeaponMp7Smg => "voyager_mp7_smg.fpa",
            Self::WeaponPaintballCarbine => "voyager_paintball_carbine.fpa",
            Self::VoyagerNighthawkDrone => "voyager_nighthawk_drone.fpa",
            Self::WildlifeHammerheadShark => "great_hammerhead_shark.fpa",
            Self::WildlifeSeaTurtle => "seaturtle.fpa",
            Self::SportSnowboard => "xtricky_snowboard.fpa",
            Self::SportSkateboard => "skate3_carbon_skateboard.fpa",
            Self::CoastalYacht => "coastal_yacht.fpa",
            Self::CoastalBuoy => "buoy.fpa",
            Self::FluidFluxRevealRock1 => "132.fpm",
            Self::FluidFluxRevealRock2 => "136.fpm",
            Self::FluidFluxRiverRock => "140.fpm",
            Self::FluidFluxBoat => "29.fpm",
            Self::FluidFluxPalm => "102.fpm",
        }
    }

    #[must_use]
    const fn is_fpm(self) -> bool {
        matches!(
            self,
            Self::FluidFluxRevealRock1
                | Self::FluidFluxRevealRock2
                | Self::FluidFluxRiverRock
                | Self::FluidFluxBoat
                | Self::FluidFluxPalm
        )
    }

    #[must_use]
    const fn default_material_kind(self) -> f32 {
        match self {
            Self::VehicleChallenger | Self::VehicleBmw1m | Self::VehicleGuntruck => {
                material_kind::CAR_PAINT
            }
            Self::WeaponUrgiCarbine
            | Self::WeaponSniperRifle
            | Self::WeaponBenelliShotgun
            | Self::WeaponMp7Smg
            | Self::WeaponPaintballCarbine
            | Self::VoyagerNighthawkDrone => material_kind::BRUSHED_STEEL,
            Self::WildlifeHammerheadShark
            | Self::WildlifeSeaTurtle
            | Self::SportSnowboard
            | Self::SportSkateboard
            | Self::CoastalYacht
            | Self::CoastalBuoy
            | Self::FluidFluxRevealRock1
            | Self::FluidFluxRevealRock2
            | Self::FluidFluxRiverRock
            | Self::FluidFluxBoat
            | Self::FluidFluxPalm => material_kind::GENERIC_PBR,
        }
    }
}

/// Submesh triangle range & material ID inside a [`CookedPropMesh`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookedPropSubmesh {
    pub material_id: u32,
    pub index_range: std::ops::Range<usize>,
}

/// Base-pose static 3D triangle mesh decoded from a cooked `FPSKIN01` `.fpa` binary.
#[derive(Debug, Clone)]
pub struct CookedPropMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<CookedPropSubmesh>,
    pub colors: Vec<[f32; 3]>,
    pub roughness: Vec<f32>,
    pub metallic: Vec<f32>,
    pub emissive: Vec<f32>,
    pub material_kinds: Vec<f32>,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

#[inline]
fn take_bytes<'a>(c: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, tail) = c.split_at_checked(n)?;
    *c = tail;
    Some(head)
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_bits(read_u32_le(b))
}

/// Validates indices against `positions.len()`, decimates cleanly when triangles exceed
/// [`MAX_COOKED_TRIS`], and builds a [`CookedPropMesh`].
fn finalize_cooked_prop_mesh(
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    raw_parts: Vec<(u32, std::ops::Range<usize>)>,
    ix_bytes: &[u8],
    aabb_min: Vec3,
    aabb_max: Vec3,
) -> Option<CookedPropMesh> {
    let nv = positions.len();
    let ni = ix_bytes.len() / 4;
    if nv == 0 || ni < 3 || !ni.is_multiple_of(3) {
        return None;
    }

    let mut raw_indices = Vec::with_capacity(ni);
    for chunk in ix_bytes.chunks_exact(4) {
        let idx = read_u32_le(chunk);
        if (idx as usize) >= nv {
            return None;
        }
        raw_indices.push(idx);
    }

    let np = raw_parts.len();
    let tri_count = ni / 3;
    let (positions, normals, uvs, indices, submeshes, aabb_min, aabb_max) = if tri_count
        > MAX_COOKED_TRIS
    {
        let stride = tri_count.div_ceil(MAX_COOKED_TRIS);
        let mut kept_ix = Vec::with_capacity(MAX_COOKED_TRIS * 3 + np * 3);
        let mut kept_parts = Vec::with_capacity(np);
        let mut tri_global = 0usize;
        for (mat_id, range) in raw_parts {
            let start = kept_ix.len();
            let part_tris = range.len() / 3;
            let mut kept_any = false;
            for (local_ti, tri) in raw_indices[range.clone()].chunks_exact(3).enumerate() {
                if tri_global.is_multiple_of(stride) || (!kept_any && local_ti + 1 == part_tris) {
                    kept_ix.extend_from_slice(tri);
                    kept_any = true;
                }
                tri_global += 1;
            }
            kept_parts.push(CookedPropSubmesh {
                material_id: mat_id,
                index_range: start..kept_ix.len(),
            });
        }
        let mut remap = vec![u32::MAX; nv];
        let mut c_pos = Vec::new();
        let mut c_norm = Vec::new();
        let mut c_uv = Vec::new();
        let mut c_mn = Vec3::splat(f32::INFINITY);
        let mut c_mx = Vec3::splat(f32::NEG_INFINITY);
        for idx in &mut kept_ix {
            let old = *idx as usize;
            let mapped = if remap[old] == u32::MAX {
                let next = c_pos.len() as u32;
                remap[old] = next;
                let p = Vec3::from_array(positions[old]);
                c_mn = c_mn.min(p);
                c_mx = c_mx.max(p);
                c_pos.push(positions[old]);
                c_norm.push(normals[old]);
                c_uv.push(uvs[old]);
                next
            } else {
                remap[old]
            };
            *idx = mapped;
        }
        (c_pos, c_norm, c_uv, kept_ix, kept_parts, c_mn, c_mx)
    } else {
        let parts = raw_parts
            .into_iter()
            .map(|(material_id, index_range)| CookedPropSubmesh {
                material_id,
                index_range,
            })
            .collect();
        (
            positions,
            normals,
            uvs,
            raw_indices,
            parts,
            aabb_min,
            aabb_max,
        )
    };

    let vcount = positions.len();
    Some(CookedPropMesh {
        positions,
        normals,
        uvs,
        indices,
        submeshes,
        colors: vec![[0.76, 0.78, 0.82]; vcount],
        roughness: vec![0.45; vcount],
        metallic: vec![0.25; vcount],
        emissive: vec![0.0; vcount],
        material_kinds: vec![material_kind::GENERIC_PBR; vcount],
        aabb_min: aabb_min.to_array(),
        aabb_max: aabb_max.to_array(),
    })
}

/// Safe, zero-`unsafe` static base-pose parser for `FPSKIN01` `.fpa` binaries.
///
/// Decodes UE cm/Z-up positions and normals into Foreplay Y-up meters, validates bounds and
/// indices, and automatically decimates meshes exceeding `30,000` triangles for fast GPU upload.
#[must_use]
pub fn parse_fpskin01_static(bytes: &[u8]) -> Option<CookedPropMesh> {
    let mut cur = bytes;
    if take_bytes(&mut cur, 8)? != b"FPSKIN01" {
        return None;
    }
    let joints = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let nv = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let ni = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let np = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    if !(1..=256).contains(&joints)
        || !(1..=FPSKIN01_MAX_VERTS).contains(&nv)
        || !(3..=FPSKIN01_MAX_INDICES).contains(&ni)
        || !ni.is_multiple_of(3)
        || !(1..=256).contains(&np)
    {
        return None;
    }
    for _ in 0..joints {
        let _ = take_bytes(&mut cur, 44)?;
        let nb = take_bytes(&mut cur, 2)?;
        let nlen = u16::from_le_bytes([nb[0], nb[1]]) as usize;
        let _ = take_bytes(&mut cur, nlen)?;
    }
    let mut raw_parts = Vec::with_capacity(np);
    let mut ix_sum = 0usize;
    for _ in 0..np {
        let mat_id = read_u32_le(take_bytes(&mut cur, 4)?);
        let count = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
        if !count.is_multiple_of(3) || ix_sum.checked_add(count)? > ni {
            return None;
        }
        raw_parts.push((mat_id, ix_sum..ix_sum + count));
        ix_sum += count;
    }
    if ix_sum != ni {
        return None;
    }
    let v_bytes = take_bytes(&mut cur, nv.checked_mul(FPSKIN01_STRIDE)?)?;
    let ix_bytes = take_bytes(&mut cur, ni.checked_mul(4)?)?;
    if !cur.is_empty() {
        return None;
    }

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for row in v_bytes.chunks_exact(FPSKIN01_STRIDE) {
        let p = Vec3::new(
            read_f32_le(&row[4..8]),
            read_f32_le(&row[8..12]),
            -read_f32_le(&row[0..4]),
        ) * 0.01;
        if !p.is_finite() {
            return None;
        }
        let n = Vec3::new(
            read_f32_le(&row[16..20]),
            read_f32_le(&row[20..24]),
            -read_f32_le(&row[12..16]),
        )
        .try_normalize()
        .unwrap_or(Vec3::Y);
        let (u, v) = (read_f32_le(&row[24..28]), read_f32_le(&row[28..32]));
        aabb_min = aabb_min.min(p);
        aabb_max = aabb_max.max(p);
        positions.push(p.to_array());
        normals.push(n.to_array());
        uvs.push([
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ]);
    }

    finalize_cooked_prop_mesh(
        positions, normals, uvs, raw_parts, ix_bytes, aabb_min, aabb_max,
    )
}

/// Safe, zero-`unsafe` static mesh parser for Unreal `FPUE5MSH` `.fpm` binaries.
///
/// Mirrors `scripts/ue_surface_mesh.py`: decodes 32-byte `pos3 + norm3 + uv2` UE cm/Z-up
/// vertices into Foreplay Y-up meters (`[py, pz, -px] * 0.01`), preserves material sections,
/// validates bounds and triangle indices, and decimates cleanly if `> 30,000` triangles.
#[must_use]
pub fn parse_fpm_static(bytes: &[u8]) -> Option<CookedPropMesh> {
    let mut cur = bytes;
    if take_bytes(&mut cur, 8)? != b"FPUE5MSH" {
        return None;
    }
    let nv = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let ni = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let np = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    if !(1..=FPM_MAX_VERTS).contains(&nv)
        || !(3..=FPM_MAX_INDICES).contains(&ni)
        || !ni.is_multiple_of(3)
        || !(1..=FPM_MAX_SECTIONS).contains(&np)
    {
        return None;
    }

    let sec_bytes = take_bytes(&mut cur, np.checked_mul(12)?)?;
    let v_bytes = take_bytes(&mut cur, nv.checked_mul(FPM_STRIDE)?)?;
    let ix_bytes = take_bytes(&mut cur, ni.checked_mul(4)?)?;
    if !cur.is_empty() {
        return None;
    }

    let mut raw_parts = Vec::with_capacity(np);
    let mut ix_sum = 0usize;
    for chunk in sec_bytes.chunks_exact(12) {
        let _slot = read_u32_le(&chunk[0..4]);
        let mat_id = read_u32_le(&chunk[4..8]);
        let count = read_u32_le(&chunk[8..12]) as usize;
        if count == 0 || !count.is_multiple_of(3) || ix_sum.checked_add(count)? > ni {
            return None;
        }
        raw_parts.push((mat_id, ix_sum..ix_sum + count));
        ix_sum += count;
    }
    if ix_sum != ni {
        return None;
    }

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    for row in v_bytes.chunks_exact(FPM_STRIDE) {
        let p = Vec3::new(
            read_f32_le(&row[4..8]),
            read_f32_le(&row[8..12]),
            -read_f32_le(&row[0..4]),
        ) * 0.01;
        let raw_n = Vec3::new(
            read_f32_le(&row[16..20]),
            read_f32_le(&row[20..24]),
            -read_f32_le(&row[12..16]),
        );
        if !p.is_finite() || !raw_n.is_finite() {
            return None;
        }
        let n = raw_n.try_normalize().unwrap_or(Vec3::Y);
        let (u, v) = (read_f32_le(&row[24..28]), read_f32_le(&row[28..32]));
        aabb_min = aabb_min.min(p);
        aabb_max = aabb_max.max(p);
        positions.push(p.to_array());
        normals.push(n.to_array());
        uvs.push([
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ]);
    }

    finalize_cooked_prop_mesh(
        positions, normals, uvs, raw_parts, ix_bytes, aabb_min, aabb_max,
    )
}

#[derive(Debug, Clone, serde::Deserialize)]
struct RawPropMaterialEntry {
    #[serde(default = "default_material_tint")]
    tint: [f32; 3],
    #[serde(default)]
    metallic: f32,
    #[serde(default = "default_material_roughness")]
    roughness: f32,
    #[serde(default)]
    albedo_png: Option<String>,
}

fn default_material_tint() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_material_roughness() -> f32 {
    0.55
}

#[derive(Debug)]
struct DecodedMipTexture {
    width: u32,
    height: u32,
    mip_levels: Vec<Vec<u8>>,
}

#[allow(dead_code)]
pub(crate) struct SrgbMipLut {
    pub(crate) to_lin: [f32; 256],
    thresh: [f32; 255],
    bucket_lo: [u8; 4096],
    bucket_hi: [u8; 4096],
}

#[inline]
fn raw_lin_to_srgb(v: f32) -> u8 {
    (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

impl SrgbMipLut {
    fn build() -> Self {
        let mut to_lin = [0.0_f32; 256];
        for (i, slot) in to_lin.iter_mut().enumerate() {
            *slot = (i as f32 / 255.0).powf(2.2);
        }
        let mut thresh = [1.0_f32; 255];
        for (k, slot) in thresh.iter_mut().enumerate() {
            let target = (k + 1) as u8;
            let mut lo = 0.0_f32;
            let mut hi = 1.0_f32;
            // Exact IEEE-754 bisection: smallest f32 in [0, 1] mapping to >= target.
            while hi.to_bits() - lo.to_bits() > 1 {
                let mid = f32::from_bits(lo.to_bits() + ((hi.to_bits() - lo.to_bits()) >> 1));
                if raw_lin_to_srgb(mid) >= target {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            *slot = hi;
        }
        let mut bucket_lo = [0u8; 4096];
        let mut bucket_hi = [0u8; 4096];
        for i in 0..4096 {
            bucket_lo[i] = raw_lin_to_srgb(i as f32 / 4096.0);
            bucket_hi[i] = raw_lin_to_srgb((i + 1) as f32 / 4096.0);
        }
        Self {
            to_lin,
            thresh,
            bucket_lo,
            bucket_hi,
        }
    }

    /// Exact bitwise-identical match for
    /// `(v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8`.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn lin_to_srgb(&self, v: f32) -> u8 {
        if !(v > 0.0) {
            return 0;
        }
        if v >= 1.0 {
            return 255;
        }
        let idx = ((v * 4096.0) as usize).min(4095);
        let mut out = self.bucket_lo[idx];
        if out != self.bucket_hi[idx] {
            while (out as usize) < 255 && v >= self.thresh[out as usize] {
                out += 1;
            }
        }
        out
    }
}

#[allow(dead_code)]
pub(crate) fn srgb_mip_lut() -> &'static SrgbMipLut {
    static LUT: OnceLock<SrgbMipLut> = OnceLock::new();
    LUT.get_or_init(SrgbMipLut::build)
}

fn build_srgb_mip_chain(img: image::RgbaImage) -> DecodedMipTexture {
    // Cap oversized textures at 1024px while keeping all standard 8..1024px props at full resolution.
    let base = if img.width() > 1024 || img.height() > 1024 {
        let scale = 1024.0 / (img.width().max(img.height()) as f32);
        let nw = ((img.width() as f32) * scale).round().max(1.0) as u32;
        let nh = ((img.height() as f32) * scale).round().max(1.0) as u32;
        image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle)
    } else {
        img
    };

    let width = base.width().max(1);
    let height = base.height().max(1);
    let max_dim = width.max(height);
    let mip_count = (max_dim.ilog2() + 1) as usize;
    let mut mip_levels = Vec::with_capacity(mip_count);
    mip_levels.push(base.into_raw());

    let lut = srgb_mip_lut();
    let srgb_to_lin = &lut.to_lin;

    let mut pw = width;
    let mut ph = height;
    for _ in 1..mip_count {
        let nw = (pw / 2).max(1);
        let nh = (ph / 2).max(1);
        let prev = mip_levels.last().expect("at least base mip exists");
        let mut next = vec![0u8; (nw * nh * 4) as usize];
        if pw & 1 == 0 && ph & 1 == 0 {
            let row_bytes = (pw * 4) as usize;
            for y in 0..nh as usize {
                let row0 = &prev[(y * 2) * row_bytes..(y * 2 + 1) * row_bytes];
                let row1 = &prev[(y * 2 + 1) * row_bytes..(y * 2 + 2) * row_bytes];
                let dst_row = &mut next[y * (nw as usize * 4)..(y + 1) * (nw as usize * 4)];
                for x in 0..nw as usize {
                    let s0 = x * 8;
                    let s1 = s0 + 4;
                    let lr = srgb_to_lin[row0[s0] as usize]
                        + srgb_to_lin[row0[s1] as usize]
                        + srgb_to_lin[row1[s0] as usize]
                        + srgb_to_lin[row1[s1] as usize];
                    let lg = srgb_to_lin[row0[s0 + 1] as usize]
                        + srgb_to_lin[row0[s1 + 1] as usize]
                        + srgb_to_lin[row1[s0 + 1] as usize]
                        + srgb_to_lin[row1[s1 + 1] as usize];
                    let lb = srgb_to_lin[row0[s0 + 2] as usize]
                        + srgb_to_lin[row0[s1 + 2] as usize]
                        + srgb_to_lin[row1[s0 + 2] as usize]
                        + srgb_to_lin[row1[s1 + 2] as usize];
                    let la = f32::from(row0[s0 + 3]) * (1.0 / 255.0)
                        + f32::from(row0[s1 + 3]) * (1.0 / 255.0)
                        + f32::from(row1[s0 + 3]) * (1.0 / 255.0)
                        + f32::from(row1[s1 + 3]) * (1.0 / 255.0);
                    let d = x * 4;
                    dst_row[d] = lut.lin_to_srgb(lr * 0.25);
                    dst_row[d + 1] = lut.lin_to_srgb(lg * 0.25);
                    dst_row[d + 2] = lut.lin_to_srgb(lb * 0.25);
                    dst_row[d + 3] = ((la * 0.25 * 255.0) + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        } else {
            for y in 0..nh {
                let sy0 = (y * 2).min(ph - 1);
                let sy1 = (y * 2 + 1).min(ph - 1);
                for x in 0..nw {
                    let sx0 = (x * 2).min(pw - 1);
                    let sx1 = (x * 2 + 1).min(pw - 1);
                    let mut lr = 0.0_f32;
                    let mut lg = 0.0_f32;
                    let mut lb = 0.0_f32;
                    let mut la = 0.0_f32;
                    for (px, py) in [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                        let off = ((py * pw + px) * 4) as usize;
                        lr += srgb_to_lin[prev[off] as usize];
                        lg += srgb_to_lin[prev[off + 1] as usize];
                        lb += srgb_to_lin[prev[off + 2] as usize];
                        la += f32::from(prev[off + 3]) * (1.0 / 255.0);
                    }
                    let out_off = ((y * nw + x) * 4) as usize;
                    next[out_off] = lut.lin_to_srgb(lr * 0.25);
                    next[out_off + 1] = lut.lin_to_srgb(lg * 0.25);
                    next[out_off + 2] = lut.lin_to_srgb(lb * 0.25);
                    next[out_off + 3] = ((la * 0.25 * 255.0) + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
        mip_levels.push(next);
        pw = nw;
        ph = nh;
    }

    DecodedMipTexture {
        width,
        height,
        mip_levels,
    }
}

#[derive(Debug)]
struct CookedCpuLibrary {
    meshes: HashMap<CookedMeshId, CookedPropMesh>,
    submesh_tex_keys: HashMap<CookedMeshId, Vec<Option<Arc<str>>>>,
    textures: HashMap<Arc<str>, Arc<DecodedMipTexture>>,
}

static COOKED_CPU_CACHE: OnceLock<Mutex<BTreeMap<PathBuf, Arc<CookedCpuLibrary>>>> =
    OnceLock::new();

fn cooked_normalization_matrix(id: CookedMeshId, mesh: &CookedPropMesh) -> Mat4 {
    let mn = Vec3::from_array(mesh.aabb_min);
    let mx = Vec3::from_array(mesh.aabb_max);
    let span = (mx - mn).max(Vec3::splat(1e-3));
    let center_xyz = (mn + mx) * 0.5;
    let center_xz = Vec3::new(center_xyz.x, mn.y, center_xyz.z);

    let (pivot, rot, scale) = match id {
        CookedMeshId::VehicleChallenger => (center_xz, Quat::from_rotation_y(PI), 4.52 / span.z),
        CookedMeshId::VehicleBmw1m => (center_xz, Quat::IDENTITY, 4.92 / span.z),
        CookedMeshId::VehicleGuntruck => (center_xz, Quat::IDENTITY, 5.00 / span.z),
        CookedMeshId::WeaponUrgiCarbine => {
            (center_xyz, Quat::from_rotation_y(FRAC_PI_2), 0.72 / span.x)
        }
        CookedMeshId::WeaponSniperRifle => (center_xyz, Quat::IDENTITY, 0.88 / span.z),
        CookedMeshId::WeaponBenelliShotgun => {
            (center_xyz, Quat::from_rotation_y(FRAC_PI_2), 0.78 / span.x)
        }
        CookedMeshId::WeaponMp7Smg => (center_xyz, Quat::from_rotation_y(FRAC_PI_2), 0.52 / span.x),
        CookedMeshId::WeaponPaintballCarbine => {
            (center_xyz, Quat::from_rotation_y(PI), 0.48 / span.z)
        }
        CookedMeshId::VoyagerNighthawkDrone => (center_xyz, Quat::IDENTITY, 1.65 / span.z),
        CookedMeshId::WildlifeHammerheadShark => (center_xyz, Quat::from_rotation_y(PI), 1.0),
        CookedMeshId::WildlifeSeaTurtle => (center_xyz, Quat::from_rotation_y(PI), 1.60 / span.z),
        CookedMeshId::SportSnowboard => (
            center_xyz,
            Quat::from_rotation_y(FRAC_PI_2)
                * Quat::from_rotation_x(-FRAC_PI_2)
                * Quat::from_rotation_z(-64.71_f32.to_radians()),
            1.58 / 14.38,
        ),
        CookedMeshId::SportSkateboard => {
            (center_xz, Quat::from_rotation_y(FRAC_PI_2), 0.80 / span.x)
        }
        CookedMeshId::CoastalYacht => (
            Vec3::new(center_xyz.x, mn.y + 0.18 * span.y, center_xyz.z),
            Quat::IDENTITY,
            18.0 / span.z,
        ),
        CookedMeshId::CoastalBuoy => (
            Vec3::new(center_xyz.x, mn.y + 0.35 * span.y, center_xyz.z),
            Quat::IDENTITY,
            2.60 / span.x,
        ),
        CookedMeshId::FluidFluxRevealRock1
        | CookedMeshId::FluidFluxRevealRock2
        | CookedMeshId::FluidFluxRiverRock => (center_xz, Quat::IDENTITY, 1.0),
        CookedMeshId::FluidFluxBoat => (
            Vec3::new(center_xyz.x, mn.y + 0.18 * span.y, center_xyz.z),
            Quat::IDENTITY,
            1.0,
        ),
        CookedMeshId::FluidFluxPalm => (
            Vec3::new(center_xyz.x, mn.y + 0.03 * span.y, center_xyz.z),
            Quat::IDENTITY,
            1.0,
        ),
    };
    Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot, Vec3::ZERO)
        * Mat4::from_translation(-pivot)
}

#[must_use]
fn fluid_flux_material_defaults(
    id: CookedMeshId,
    material_id: u32,
) -> Option<([f32; 3], f32, f32, f32)> {
    match id {
        CookedMeshId::FluidFluxRevealRock1 => {
            Some(([0.16, 0.18, 0.16], 0.02, 0.72, material_kind::BASALT_ROCK))
        }
        CookedMeshId::FluidFluxRevealRock2 => {
            Some(([0.18, 0.19, 0.16], 0.02, 0.75, material_kind::BASALT_ROCK))
        }
        CookedMeshId::FluidFluxRiverRock => {
            Some(([0.13, 0.15, 0.16], 0.02, 0.34, material_kind::BASALT_ROCK))
        }
        CookedMeshId::FluidFluxBoat => Some(match material_id {
            27 => ([0.46, 0.28, 0.16], 0.04, 0.62, material_kind::GENERIC_PBR),
            28 => ([0.56, 0.38, 0.22], 0.02, 0.68, material_kind::GENERIC_PBR),
            25 => ([0.28, 0.18, 0.11], 0.04, 0.64, material_kind::GENERIC_PBR),
            26 => ([0.16, 0.38, 0.44], 0.08, 0.42, material_kind::GENERIC_PBR),
            593 => ([0.65, 0.67, 0.70], 0.85, 0.32, material_kind::BRUSHED_STEEL),
            _ => ([0.44, 0.30, 0.18], 0.04, 0.64, material_kind::GENERIC_PBR),
        }),
        CookedMeshId::FluidFluxPalm => {
            Some(([0.24, 0.35, 0.14], 0.02, 0.74, material_kind::GENERIC_PBR))
        }
        _ => None,
    }
}

fn resolve_cooked_mesh_path(
    props_dir: &Path,
    canonical_props: &Path,
    id: CookedMeshId,
) -> Option<PathBuf> {
    let direct = props_dir.join(id.filename());
    if direct.is_file() {
        return Some(direct);
    }
    if id.is_fpm() {
        for anc in canonical_props.ancestors().take(4) {
            let sibling = anc
                .join("port-archives/fluid-flux/scene/meshes")
                .join(id.filename());
            if sibling.is_file() {
                return Some(sibling);
            }
            let repo_rel = anc
                .join("port_mounts/port-archives/fluid-flux/scene/meshes")
                .join(id.filename());
            if repo_rel.is_file() {
                return Some(repo_rel);
            }
        }
    }
    None
}

type MipTextureCache = HashMap<String, Option<(Arc<str>, Arc<DecodedMipTexture>)>>;

fn apply_materials_and_normalize(
    id: CookedMeshId,
    mut mesh: CookedPropMesh,
    props_dir: &Path,
    materials: &HashMap<u32, RawPropMaterialEntry>,
    tex_cache: &mut MipTextureCache,
    decoded_textures: &mut HashMap<Arc<str>, Arc<DecodedMipTexture>>,
) -> (CookedPropMesh, Vec<Option<Arc<str>>>) {
    let default_kind = id.default_material_kind();
    let mut submesh_tex_keys = Vec::with_capacity(mesh.submeshes.len());
    for sub in &mesh.submeshes {
        let entry = materials.get(&sub.material_id);
        let fallback_mat = if entry.is_none() {
            fluid_flux_material_defaults(id, sub.material_id)
        } else {
            None
        };
        let tint = entry.map_or(fallback_mat.map_or([0.76, 0.78, 0.82], |m| m.0), |m| m.tint);
        let metallic = entry.map_or(fallback_mat.map_or(0.25, |m| m.1), |m| {
            m.metallic.clamp(0.0, 1.0)
        });
        let raw_roughness = entry.map_or(fallback_mat.map_or(0.45, |m| m.2), |m| {
            m.roughness.clamp(0.04, 1.0)
        });
        let roughness = if entry.is_some() && raw_roughness >= 0.99 {
            match id {
                CookedMeshId::WildlifeHammerheadShark | CookedMeshId::WildlifeSeaTurtle => 0.34,
                CookedMeshId::SportSnowboard | CookedMeshId::CoastalYacht => 0.36,
                _ => raw_roughness,
            }
        } else {
            raw_roughness
        };

        let is_glow =
            (id == CookedMeshId::VoyagerNighthawkDrone && tint[2] > 0.75 && tint[1] < 0.25)
                || (id == CookedMeshId::WeaponBenelliShotgun && tint[1] > 0.85 && tint[0] < 0.1);
        let (emissive, mat_kind) = if is_glow {
            (1.8, material_kind::EMISSIVE_TECH)
        } else {
            (0.0, fallback_mat.map_or(default_kind, |m| m.3))
        };

        let tex_key = entry
            .and_then(|m| m.albedo_png.as_deref())
            .filter(|name| !name.is_empty() && !name.contains("..") && !name.contains('/'))
            .and_then(|name| {
                let loaded = tex_cache.entry(name.to_owned()).or_insert_with(|| {
                    let p = props_dir.join(name);
                    std::fs::read(&p)
                        .ok()
                        .and_then(|b| image::load_from_memory(&b).ok())
                        .map(|im| {
                            let key: Arc<str> = Arc::from(name);
                            let mips = Arc::new(build_srgb_mip_chain(im.to_rgba8()));
                            (key, mips)
                        })
                });
                loaded.as_ref().map(|(key, mips)| {
                    decoded_textures
                        .entry(Arc::clone(key))
                        .or_insert_with(|| Arc::clone(mips));
                    Arc::clone(key)
                })
            });
        submesh_tex_keys.push(tex_key);

        let linear_tint = [tint[0].max(0.0), tint[1].max(0.0), tint[2].max(0.0)];
        for &idx in &mesh.indices[sub.index_range.clone()] {
            let vi = idx as usize;
            if vi >= mesh.positions.len() {
                continue;
            }
            let vertex_col = if id == CookedMeshId::FluidFluxPalm && entry.is_none() {
                let pos = mesh.positions[vi];
                let radial = pos[0].hypot(pos[2]);
                let canopy_h = ((pos[1] - 6.8) / 2.6).clamp(0.0, 1.0);
                let canopy_r = ((radial - 0.9) / 1.1).clamp(0.0, 1.0);
                let frond = canopy_h.max(canopy_r);
                lerp3([0.36, 0.27, 0.19], [0.15, 0.38, 0.09], frond)
            } else {
                linear_tint
            };
            mesh.colors[vi] = vertex_col;
            mesh.roughness[vi] = roughness;
            mesh.metallic[vi] = metallic;
            mesh.emissive[vi] = emissive;
            mesh.material_kinds[vi] = mat_kind;
        }
    }

    let norm_mat = cooked_normalization_matrix(id, &mesh);
    let nmat = Mat3::from_mat4(norm_mat);
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for (p, n) in mesh.positions.iter_mut().zip(&mut mesh.normals) {
        let tp = norm_mat.transform_point3(Vec3::from_array(*p));
        let tn = (nmat * Vec3::from_array(*n))
            .try_normalize()
            .unwrap_or(Vec3::Y);
        *p = tp.to_array();
        *n = tn.to_array();
        mn = mn.min(tp);
        mx = mx.max(tp);
    }
    mesh.aabb_min = mn.to_array();
    mesh.aabb_max = mx.to_array();
    (mesh, submesh_tex_keys)
}

fn load_or_get_cooked_cpu_library(props_dir: &Path) -> Arc<CookedCpuLibrary> {
    let key = props_dir
        .canonicalize()
        .unwrap_or_else(|_| props_dir.to_path_buf());
    let cache = COOKED_CPU_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(existing) = guard.get(&key)
    {
        return Arc::clone(existing);
    }

    let materials: HashMap<u32, RawPropMaterialEntry> =
        std::fs::read(props_dir.join("materials.json"))
            .ok()
            .and_then(|bytes| {
                serde_json::from_slice::<HashMap<String, RawPropMaterialEntry>>(&bytes).ok()
            })
            .map(|raw| {
                raw.into_iter()
                    .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
                    .collect()
            })
            .unwrap_or_default();

    let mut tex_cache: MipTextureCache = HashMap::new();
    let mut decoded_textures: HashMap<Arc<str>, Arc<DecodedMipTexture>> = HashMap::new();
    let mut meshes = HashMap::new();
    let mut submesh_tex_keys = HashMap::new();
    for &id in &CookedMeshId::ALL {
        let Some(path) = resolve_cooked_mesh_path(props_dir, &key, id) else {
            continue;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Some(parsed) = (if id.is_fpm() {
            parse_fpm_static(&bytes)
        } else {
            parse_fpskin01_static(&bytes)
        }) else {
            continue;
        };
        let (normalized, tex_keys) = apply_materials_and_normalize(
            id,
            parsed,
            props_dir,
            &materials,
            &mut tex_cache,
            &mut decoded_textures,
        );
        meshes.insert(id, normalized);
        submesh_tex_keys.insert(id, tex_keys);
    }

    let lib = Arc::new(CookedCpuLibrary {
        meshes,
        submesh_tex_keys,
        textures: decoded_textures,
    });
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, Arc::clone(&lib));
    }
    lib
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CookedInstanceUniform {
    model: [[f32; 4]; 4],
    tint_meta: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
struct CookedDrawInstance {
    id: CookedMeshId,
    uniform: CookedInstanceUniform,
}

#[derive(Debug)]
struct PendingTexUpload {
    texture: Texture,
    mips: Arc<DecodedMipTexture>,
}

#[derive(Debug)]
struct CookedGpuSubmesh {
    index_start: u32,
    index_count: u32,
    tex_bg: Arc<BindGroup>,
}

#[derive(Debug)]
struct CookedGpuMesh {
    vb: Buffer,
    ib: Buffer,
    submeshes: Vec<CookedGpuSubmesh>,
}

#[derive(Debug)]
struct CookedGpuLibrary {
    meshes: HashMap<CookedMeshId, CookedGpuMesh>,
}

/// GPU-aligned dynamic 3D world-prop vertex (64 bytes = 4 × 16-byte SIMD/GPU lanes, zero padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PropVertex {
    /// World-space vertex position in meters (Y-up).
    pub pos: [f32; 3],
    /// World-space outward unit normal.
    pub normal: [f32; 3],
    /// Surface UV coordinates (`[u, v]` in `[0, 1]`; for waterfall, `u` = lateral, `v` = cliff-to-plunge).
    pub uv: [f32; 2],
    /// `[r, g, b, roughness]` — linear RGB albedo + perceptual roughness in `[0.04, 1.0]`.
    pub color_rough: [f32; 4],
    /// `[metallic, emissive_strength, material_kind, alpha]`
    /// (for waterfall vertices: `x` = `foam_weight`, `y` = glint boost, `z` = `WATERFALL`, `w` = `alpha`).
    pub metal_emissive: [f32; 4],
}

impl PropVertex {
    /// Vertex attribute descriptors for `PropVertex`.
    pub const ATTRIBS: [VertexAttribute; 5] = vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Float32x4,
    ];

    /// `wgpu` vertex buffer layout matching `PropVertex`.
    pub const LAYOUT: VertexBufferLayout<'static> = VertexBufferLayout {
        array_stride: std::mem::size_of::<PropVertex>() as BufferAddress,
        step_mode: VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };

    /// Construct a `PropVertex` with sanitized roughness/metallic/alpha ranges.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pos: Vec3,
        normal: Vec3,
        uv: [f32; 2],
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
        alpha: f32,
    ) -> Self {
        let n = normal.try_normalize().unwrap_or(Vec3::Y);
        Self {
            pos: pos.to_array(),
            normal: n.to_array(),
            uv,
            color_rough: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                roughness.clamp(0.04, 1.0),
            ],
            metal_emissive: [
                metallic.clamp(0.0, 1.0),
                emissive.max(0.0),
                material_kind,
                alpha.clamp(0.0, 1.0),
            ],
        }
    }
}

/// GPU uniform block for [`FernbankWorldPropsPass`] (144 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldPropsUniform {
    /// Column-major clip matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// `[eye.x, eye.y, eye.z, time_s]` in world meters and seconds.
    pub eye_time: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, flood_surge]` (unit sun dir, flood surge in `[0, 1]`).
    pub sun_surge: [f32; 4],
    /// `[sun_r, sun_g, sun_b, fog_density]` (HDR sun radiance + aerial fog density).
    pub sun_fog: [f32; 4],
    /// `[sky_r, sky_g, sky_b, linear_target]` (zenith sky tint; `w = 1.0` for HDR/sRGB targets).
    pub sky_meta: [f32; 4],
    /// `[fog_r, fog_g, fog_b, ground_y]` (horizon fog tint + sea/ground height reference).
    pub fog_ground: [f32; 4],
}

/// Derive physically plausible sun radiance, zenith sky tint, and horizon fog color from `sun_dir`.
pub fn atmosphere_for_sun(sun_dir: Vec3) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let elev = sun_dir.y.clamp(-0.3, 1.0);
    let day = ((elev + 0.08) / 0.28).clamp(0.0, 1.0);
    let golden = (1.0 - (elev.max(0.0) / 0.42).clamp(0.0, 1.0)) * day;

    let noon_sun = [2.45_f32, 2.32, 2.10];
    let dusk_sun = [2.65_f32, 1.52, 0.82];
    let night_sun = [0.22_f32, 0.30, 0.48];
    let sun_day = lerp3(noon_sun, dusk_sun, golden);
    let sun_rgb = lerp3(night_sun, sun_day, day);

    let noon_sky = [0.34_f32, 0.56, 0.92];
    let dusk_sky = [0.44_f32, 0.36, 0.52];
    let night_sky = [0.05_f32, 0.08, 0.16];
    let sky_day = lerp3(noon_sky, dusk_sky, golden);
    let sky_rgb = lerp3(night_sky, sky_day, day);

    let noon_fog = [0.64_f32, 0.77, 0.90];
    let dusk_fog = [0.82_f32, 0.58, 0.44];
    let night_fog = [0.06_f32, 0.09, 0.16];
    let fog_day = lerp3(noon_fog, dusk_fog, golden);
    let fog_rgb = lerp3(night_fog, fog_day, day);

    (sun_rgb, sky_rgb, fog_rgb)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Returns `true` when the render target expects linear RGB values directly
/// (either a floating-point HDR attachment like `Rgba16Float` or a hardware sRGB target).
#[inline]
fn target_expects_linear(format: TextureFormat) -> bool {
    format.is_srgb()
        || matches!(
            format,
            TextureFormat::Rgba16Float | TextureFormat::Rgba32Float | TextureFormat::Rg11b10Ufloat
        )
}

/// WGSL shader module containing both the Opaque PBR World Props pipeline (`vs_opaque`/`fs_opaque`)
/// and the Translucent Animated Waterfall Curtain pipeline (`vs_waterfall`/`fs_waterfall`).
pub const FERNBANK_WORLD_PROPS_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct WorldPropsUniform {
    view_proj: mat4x4f,
    eye_time: vec4f,    // xyz: camera eye (m), w: time_s
    sun_surge: vec4f,   // xyz: unit sun dir, w: flood_surge [0..1]
    sun_fog: vec4f,     // rgb: HDR sun radiance, w: fog_density
    sky_meta: vec4f,    // rgb: zenith sky tint, w: linear_target (1.0 = HDR/sRGB, 0.0 = gamma)
    fog_ground: vec4f,  // rgb: horizon fog color, w: ground_y
}

struct CookedInstanceUniform {
    model: mat4x4f,
    tint_meta: vec4f,   // rgb: multiplier (or <0 -> ignore), w: material_kind override (or <0 -> keep)
}

@group(0) @binding(0) var<uniform> u: WorldPropsUniform;

struct VertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
}

fn safe_normalize(v: vec3f, fallback: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash22(p: vec2f) -> vec2f {
    var p3 = fract(vec3f(p.x, p.y, p.x) * vec3f(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash31(p: vec3f) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let a = hash21(i + vec2f(0.0, 0.0));
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fn noise3(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i + vec3f(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3f(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3f(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3f(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3f(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3f(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3f(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3f(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, w.x);
    let nx10 = mix(n010, n110, w.x);
    let nx01 = mix(n001, n101, w.x);
    let nx11 = mix(n011, n111, w.x);
    let nxy0 = mix(nx00, nx10, w.y);
    let nxy1 = mix(nx01, nx11, w.y);
    return mix(nxy0, nxy1, w.z);
}

fn fbm2(p: vec2f) -> f32 {
    var v = 0.0;
    var amp = 0.55;
    var freq = p;
    for (var i = 0; i < 3; i = i + 1) {
        v += amp * value_noise(freq);
        freq = freq * 2.07 + vec2f(17.3, 9.1);
        amp *= 0.5;
    }
    return v;
}

fn fbm3(p: vec3f) -> f32 {
    var v = 0.0;
    var amp = 0.54;
    var freq = p;
    for (var i = 0; i < 3; i = i + 1) {
        v += amp * noise3(freq);
        freq = freq * 2.09 + vec3f(13.7, 7.3, 19.1);
        amp *= 0.5;
    }
    return v;
}

// Returns vec4f(edge_crack_dist, grad_x, grad_y, cell_id) with analytical Voronoi edge gradient.
fn voronoi_rock(p: vec2f) -> vec4f {
    let n = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    var r1 = vec2f(0.0);
    var r2 = vec2f(0.0);
    var cell_id = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2f(f32(i), f32(j));
            let o = hash22(n + g);
            let r = g + (0.14 + 0.72 * o) - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                r2 = r1;
                d1 = d;
                r1 = r;
                cell_id = o.x;
            } else if (d < d2) {
                d2 = d;
                r2 = r;
            }
        }
    }
    let len1 = sqrt(max(d1, 1e-6));
    let len2 = sqrt(max(d2, 1e-6));
    let crack = len2 - len1;
    let grad = r1 / len1 - r2 / len2;
    return vec4f(crack, grad.x, grad.y, cell_id);
}

fn triplanar_fbm_grad(p: vec3f, tri_w: vec3f, scale: f32) -> vec4f {
    let eps = 0.06;
    let pyz = p.yz * scale;
    let pxz = p.xz * scale;
    let pxy = p.xy * scale;

    let hyz = fbm2(pyz);
    let hyz_u = (fbm2(pyz + vec2f(eps, 0.0)) - hyz) / eps;
    let hyz_v = (fbm2(pyz + vec2f(0.0, eps)) - hyz) / eps;

    let hxz = fbm2(pxz);
    let hxz_u = (fbm2(pxz + vec2f(eps, 0.0)) - hxz) / eps;
    let hxz_v = (fbm2(pxz + vec2f(0.0, eps)) - hxz) / eps;

    let hxy = fbm2(pxy);
    let hxy_u = (fbm2(pxy + vec2f(eps, 0.0)) - hxy) / eps;
    let hxy_v = (fbm2(pxy + vec2f(0.0, eps)) - hxy) / eps;

    let val = hyz * tri_w.x + hxz * tri_w.y + hxy * tri_w.z;
    let grad = vec3f(0.0, hyz_u, hyz_v) * (tri_w.x * scale)
             + vec3f(hxz_u, 0.0, hxz_v) * (tri_w.y * scale)
             + vec3f(hxy_u, hxy_v, 0.0) * (tri_w.z * scale);
    return vec4f(grad, val);
}

fn d_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn v_smith_ggx_correlated(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ggxv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let ggxl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(ggxv + ggxl, 1e-5);
}

fn f_schlick(vdot_h: f32, f0: vec3f) -> vec3f {
    let f = pow(clamp(1.0 - vdot_h, 0.0, 1.0), 5.0);
    return f0 + (vec3f(1.0) - f0) * f;
}

fn sample_env_sky(dir: vec3f, sun_dir: vec3f, sky_rgb: vec3f, fog_rgb: vec3f, sun_rgb: vec3f) -> vec3f {
    let up = clamp(dir.y, -1.0, 1.0);
    let ground = vec3f(0.11, 0.12, 0.10) * (0.45 + 0.55 * clamp(sun_dir.y + 0.25, 0.0, 1.0));
    let horizon_mix = smoothstep(-0.15, 0.45, up);
    let zenith_mix = smoothstep(0.05, 0.85, up);
    var env = mix(ground, fog_rgb * 0.85, horizon_mix);
    env = mix(env, sky_rgb * 1.15, zenith_mix);
    let sun_glow = pow(max(dot(dir, sun_dir), 0.0), 32.0);
    env += sun_rgb * (0.28 * sun_glow);
    return env;
}

fn apply_height_fog(color: vec3f, world_pos: vec3f, view_dir: vec3f) -> vec3f {
    let eye = u.eye_time.xyz;
    let sun_dir = safe_normalize(u.sun_surge.xyz, vec3f(0.4, 0.8, 0.4));
    let dist = length(world_pos - eye);
    let density = u.sun_fog.w;
    let h_above = max(world_pos.y - u.fog_ground.w, 0.0);
    let height_att = exp(-h_above * 0.018);
    let fog_amount = 1.0 - exp(-dist * density * (0.35 + 0.65 * height_att));
    let mie = pow(max(dot(-view_dir, sun_dir), 0.0), 6.0);
    let fog_color = u.fog_ground.rgb + u.sun_fog.rgb * (0.22 * mie);
    return mix(color, fog_color, clamp(fog_amount, 0.0, 0.88));
}

fn encode_output(linear_rgb: vec3f) -> vec3f {
    let c = max(linear_rgb, vec3f(0.0));
    return select(pow(c, vec3f(1.0 / 2.2)), c, u.sky_meta.w > 0.5);
}

// ============================================================================
// 1. Opaque PBR World Props Pipeline (Procedural AAA Triplanar + Cooked UV)
// ============================================================================

@vertex
fn vs_opaque(in: VertexIn) -> VertexOut {
    let clip = u.view_proj * vec4f(in.pos, 1.0);
    let n = safe_normalize(in.normal, vec3f(0.0, 1.0, 0.0));
    return VertexOut(clip, in.pos, n, in.uv, in.color_rough, in.metal_emissive);
}

struct SurfaceEval {
    albedo: vec3f,
    normal: vec3f,
    roughness: f32,
    metallic: f32,
    emissive: f32,
    clearcoat: f32,
    f0_override: vec3f,
    snow_glint: f32,
    sss_fill: vec3f,
}

fn eval_basalt_rock(
    P: vec3f,
    Ng: vec3f,
    base_albedo: vec3f,
    base_rough: f32,
    base_metal: f32,
    time: f32,
    surge: f32,
) -> SurfaceEval {
    let tri_raw = pow(abs(Ng), vec3f(5.0));
    let tri_w = tri_raw / max(tri_raw.x + tri_raw.y + tri_raw.z, 1e-4);

    // Strong 3D FBM domain warp breaks up flat box planes into natural craggy volcanic stone.
    let warp_v = vec3f(
        fbm3(P * 0.36 + vec3f(1.7, 0.0, 3.2)) - 0.5,
        fbm3(P * 0.36 + vec3f(7.1, 4.3, 0.9)) - 0.5,
        fbm3(P * 0.36 + vec3f(2.9, 8.5, 5.4)) - 0.5,
    ) * 1.45;
    let pw = P + warp_v;

    // Subtle stratified basalt fracture veins (non-tiling) + organic multi-octave FBM relief.
    let mac_yz = voronoi_rock(vec2f(pw.y * 0.32, pw.z * 0.72));
    let mac_xz = voronoi_rock(pw.xz * 0.58);
    let mac_xy = voronoi_rock(vec2f(pw.x * 0.72, pw.y * 0.32));

    let mac_crack = mac_yz.x * tri_w.x + mac_xz.x * tri_w.y + mac_xy.x * tri_w.z;
    let bevel_mac_yz = 1.0 - smoothstep(0.0, 0.14, mac_yz.x);
    let bevel_mac_xz = 1.0 - smoothstep(0.0, 0.14, mac_xz.x);
    let bevel_mac_xy = 1.0 - smoothstep(0.0, 0.14, mac_xy.x);

    let g_mac = vec3f(0.0, mac_yz.y * 0.32, mac_yz.z * 0.72) * (tri_w.x * bevel_mac_yz)
              + vec3f(mac_xz.y * 0.58, 0.0, mac_xz.z * 0.58) * (tri_w.y * bevel_mac_xz)
              + vec3f(mac_xy.y * 0.72, mac_xy.z * 0.32, 0.0) * (tri_w.z * bevel_mac_xy);

    let fbm_macro = triplanar_fbm_grad(pw, tri_w, 0.75);
    let fbm_mid = triplanar_fbm_grad(pw + vec3f(4.3, 1.9, 7.1), tri_w, 2.2);
    let fbm_hi = triplanar_fbm_grad(P, tri_w, 5.6);
    let fbm_fine = fbm3(P * 14.5);

    let grad_total = g_mac * 0.30 + fbm_macro.xyz * 0.85 + fbm_mid.xyz * 0.45 + fbm_hi.xyz * 0.18;
    let grad_tan = grad_total - Ng * dot(grad_total, Ng);
    let cam_dist = length(u.eye_time.xyz - P);
    let bump_fade = 1.0 - smoothstep(65.0, 220.0, cam_dist);
    var N = safe_normalize(Ng - grad_tan * (0.55 * bump_fade), Ng);

    // Natural organic volcanic mineral variation + crevice AO (without polygon mosaic outlines).
    let crack_ao = 0.65 + 0.35 * smoothstep(0.01, 0.12, mac_crack);
    let mineral_var = fbm3(pw * 0.48);
    let mineral_tint = mix(vec3f(0.72, 0.75, 0.79), vec3f(1.18, 1.12, 1.04), mineral_var);
    let strata = 0.86 + 0.28 * value_noise(vec2f(P.y * 1.95 + warp_v.x * 1.4, P.x * 0.14 + P.z * 0.14));
    var albedo = base_albedo * mineral_tint * strata * crack_ao * (0.72 + 0.48 * fbm_macro.w) * (0.84 + 0.32 * fbm_fine);
    var roughness = clamp(base_rough + (0.5 - fbm_hi.w) * 0.22 + (1.0 - crack_ao) * 0.16, 0.14, 0.96);

    // Lush mossy green lichen accumulation on upward-facing micro/macro normals (N.y > 0.45).
    let up_mask = smoothstep(0.45, 0.76, N.y);
    let moss_macro = fbm3(P * 0.42 + vec3f(3.1, 0.0, 7.4));
    let moss_detail = fbm3(P * 2.25 + vec3f(11.3, 4.7, 2.9));
    let moss_pattern = moss_macro * 0.64 + moss_detail * 0.36;
    let green_bias = clamp((base_albedo.g - base_albedo.r) * 7.0, 0.0, 0.32);
    let moss_mask = clamp(
        up_mask * smoothstep(0.36 - green_bias, 0.66 - green_bias * 0.4, moss_pattern),
        0.0,
        0.92,
    );
    let moss_deep = vec3f(0.045, 0.118, 0.036);
    let moss_lichen = vec3f(0.165, 0.218, 0.072);
    let moss_albedo = mix(moss_deep, moss_lichen, smoothstep(0.45, 0.84, moss_detail))
                    * (0.75 + 0.35 * crack_ao);
    albedo = mix(albedo, moss_albedo, moss_mask);
    roughness = mix(roughness, 0.88, moss_mask);
    // Smooth rock crevices slightly beneath soft moss cushions.
    N = safe_normalize(mix(N, Ng, moss_mask * 0.38), N);

    // Wet dark mineral sheen near waterfall spray (supports both Fernbank overlook & fluid_flux sandbox).
    let in_sandbox = length(P.xz) < 48.0;
    let plunge_xz = select(vec2f(147.0, -80.5), vec2f(0.0, -6.68), in_sandbox);
    let base_y_ref = select(2.5, 0.0, in_sandbox);
    let rel_y = P.y - base_y_ref;
    let low_wet = 1.0 - smoothstep(3.0, 8.0, rel_y);
    let plunge_dist = length(P.xz - plunge_xz);
    let plunge_spray = (1.0 - smoothstep(6.5, 22.0, plunge_dist))
                     * (1.0 - smoothstep(6.5, 23.0 + 9.0 * surge, rel_y));
    let base_wet = clamp((0.50 - base_rough) * 2.2, 0.0, 1.0);
    let wetness = clamp(
        max(max(low_wet, plunge_spray), base_wet)
            + 0.24 * surge * (1.0 - smoothstep(6.0, 24.0, plunge_dist)),
        0.0,
        1.0,
    );
    if (wetness > 0.01) {
        // Porous dark mineral darkening + specular water-film sheen.
        albedo *= mix(1.0, 0.42, wetness);
        roughness = mix(roughness, 0.11, wetness * (1.0 - moss_mask * 0.45));
        // Subtle animated waterfall spray shimmer running down wet vertical rock faces.
        let side_mask = 1.0 - smoothstep(0.65, 0.95, abs(Ng.y));
        if (side_mask > 0.05) {
            let drip = value_noise(vec2f((P.x + P.z) * 2.2, P.y * 1.4 + time * 1.65));
            let drip_g = vec3f(0.0, (drip - 0.5) * 0.18, (drip - 0.5) * 0.18);
            N = safe_normalize(N + (drip_g - N * dot(drip_g, N)) * (wetness * side_mask * 0.35), N);
        }
    }

    let f0 = mix(vec3f(0.04), vec3f(0.062), wetness);
    return SurfaceEval(albedo, N, roughness, base_metal, 0.0, 0.0, f0, 0.0, vec3f(0.0));
}

fn eval_concrete(
    P: vec3f,
    Ng: vec3f,
    uv: vec2f,
    base_albedo: vec3f,
    base_rough: f32,
    base_metal: f32,
) -> SurfaceEval {
    let tri_raw = pow(abs(Ng), vec3f(5.0));
    let tri_w = tri_raw / max(tri_raw.x + tri_raw.y + tri_raw.z, 1e-4);

    // Multi-scale triplanar concrete pour + sand aggregate + fine mineral speckle.
    let pour = fbm3(P * 0.55);
    let agg_grad = triplanar_fbm_grad(P, tri_w, 7.5);
    let speckle = fbm3(P * 26.0);

    // Form-tie seam lines (walls) & expansion joints (horizontal pads).
    let is_horiz = smoothstep(0.55, 0.85, abs(Ng.y));
    let u_wall = P.x + P.z;
    let v_wall = P.y;
    let panel_u = abs(fract(u_wall / 2.4) - 0.5) * 2.4;
    let panel_v = abs(fract(v_wall / 1.2) - 0.5) * 1.2;
    let wall_seam = 1.0 - smoothstep(0.015, 0.055, min(panel_u, panel_v));

    // Recessed circular form-tie dimples centered inside concrete wall panels.
    let tie_cell = vec2f(fract(u_wall / 1.2 + 0.5) - 0.5, fract(v_wall / 1.2 + 0.5) - 0.5);
    let tie_dist = length(tie_cell * 1.2);
    let form_tie = (1.0 - smoothstep(0.032, 0.068, tie_dist)) * (1.0 - is_horiz);

    // 3m x 3m pad expansion joint grid.
    let pad_x = abs(fract(P.x / 3.0) - 0.5) * 3.0;
    let pad_z = abs(fract(P.z / 3.0) - 0.5) * 3.0;
    let pad_joint = 1.0 - smoothstep(0.018, 0.062, min(pad_x, pad_z));

    let joint_mask = clamp(mix(wall_seam, pad_joint, is_horiz) + form_tie * 0.85, 0.0, 1.0);

    // Drip weathering + bottom ambient-occlusion grime + subtle chamfered UV edge wear.
    let drip = fbm2(vec2f((P.x + P.z) * 1.35, P.y * 0.28));
    let bottom_grime = smoothstep(0.0, 0.36, uv.y);
    let edge_d = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let edge_wear = (1.0 - smoothstep(0.0, 0.055, edge_d)) * 0.08;

    let grad_tan = agg_grad.xyz - Ng * dot(agg_grad.xyz, Ng);
    let cam_dist = length(u.eye_time.xyz - P);
    let bump_fade = 1.0 - smoothstep(35.0, 130.0, cam_dist);
    let N = safe_normalize(Ng - grad_tan * (0.24 * bump_fade), Ng);

    var albedo = base_albedo
        * (0.80 + 0.28 * pour)
        * (0.86 + 0.28 * speckle)
        * (0.74 + 0.26 * bottom_grime)
        * (0.88 + 0.18 * drip);
    albedo = albedo * (1.0 - 0.36 * joint_mask) + vec3f(edge_wear);

    let roughness = clamp(
        base_rough + (0.5 - agg_grad.w) * 0.18 + joint_mask * 0.12,
        0.42,
        0.98,
    );
    let f0 = mix(vec3f(0.04), albedo, base_metal);
    return SurfaceEval(albedo, N, roughness, base_metal, 0.0, 0.0, f0, 0.0, vec3f(0.0));
}

fn eval_snow_pack(
    P: vec3f,
    Ng: vec3f,
    L: vec3f,
    V: vec3f,
    base_albedo: vec3f,
    base_rough: f32,
) -> SurfaceEval {
    // Directional wind-swept sastrugi micro-ripples across alpine kickers & carved trenches.
    let wind_dir = vec2f(0.84, 0.542);
    let cross_dir = vec2f(-wind_dir.y, wind_dir.x);
    let warp = (fbm2(P.xz * 0.55) - 0.5) * 1.4;
    let u_along = dot(P.xz, wind_dir) * 0.65 + warp * 0.45;
    let u_cross = dot(P.xz, cross_dir) * 2.85 + warp;

    let eps = 0.04;
    let wave = sin(u_cross * 2.1 + fbm2(vec2f(u_along, u_cross * 0.4)) * 2.6);
    let wave_x = sin((u_cross + cross_dir.x * 2.85 * eps) * 2.1 + fbm2(vec2f(u_along, u_cross * 0.4)) * 2.6);
    let wave_z = sin((u_cross + cross_dir.y * 2.85 * eps) * 2.1 + fbm2(vec2f(u_along, u_cross * 0.4)) * 2.6);

    let g_xz = vec3f((wave_x - wave) / eps, 0.0, (wave_z - wave) / eps);
    let grad_tan = g_xz - Ng * dot(g_xz, Ng);
    let cam_dist = length(u.eye_time.xyz - P);
    let ripple_fade = 1.0 - smoothstep(25.0, 95.0, cam_dist);
    let N = safe_normalize(Ng - grad_tan * (0.14 * ripple_fade), Ng);

    let drift = fbm2(P.xz * 0.95);
    let albedo = base_albedo * (0.93 + 0.09 * drift + 0.04 * wave);
    let roughness = clamp(base_rough * (0.78 + 0.34 * drift), 0.28, 0.82);

    // Subsurface cool-blue shadow scattering + forward crest translucency.
    let ndotl_raw = dot(N, L);
    let shadow_weight = pow(clamp(1.0 - max(ndotl_raw, 0.0), 0.0, 1.0), 1.6);
    let back_scatter = pow(max(dot(V, safe_normalize(-L + N * 0.45, -L)), 0.0), 3.0);
    let sss_fill = vec3f(0.24, 0.48, 0.86) * (0.28 * shadow_weight)
                 + vec3f(0.45, 0.72, 1.0) * (0.26 * back_scatter);

    // Dual-layer stochastic ice-crystal sun glints.
    let H = safe_normalize(L + V, N);
    let view_spark = pow(max(dot(H, N), 0.0), 18.0);
    let cell_a = floor(P * 22.0);
    let cell_b = floor(P * 46.0 + vec3f(7.3, 3.1, 11.7));
    let sparkle_a = step(0.935, hash31(cell_a));
    let sparkle_b = step(0.962, hash31(cell_b)) * 1.45;
    let glint_fade = 1.0 - smoothstep(14.0, 58.0, cam_dist);
    let snow_glint = (sparkle_a + sparkle_b) * view_spark * 2.6 * glint_fade;

    return SurfaceEval(albedo, N, roughness, 0.0, 0.0, 0.0, vec3f(0.04), snow_glint, sss_fill);
}

fn eval_lagoon_water(
    P: vec3f,
    Ng: vec3f,
    base_albedo: vec3f,
    time: f32,
    surge: f32,
) -> SurfaceEval {
    // Plunge lagoon center [148.72, -78.56] & spillway flow (physical PBR olive-emerald, zero neon glow).
    let d_plunge = length(P.xz - vec2f(148.72, -78.56));
    let ring_wave = sin(d_plunge * 3.1 - time * (5.2 + 4.2 * surge)) * exp(-d_plunge * 0.065);
    let caust_a = fbm2(P.xz * 0.95 - vec2f(0.0, time * 1.35));
    let caust_b = fbm2(P.xz * 1.85 + vec2f(time * 0.75, -time * 1.05));
    let caustic = pow(clamp(1.0 - abs(caust_a - caust_b) * 2.8, 0.0, 1.0), 2.5);

    let ripple_gx = (fbm2((P.xz + vec2f(0.08, 0.0)) * 1.8 + time * 0.6) - caust_b) * 1.6;
    let ripple_gz = (fbm2((P.xz + vec2f(0.0, 0.08)) * 1.8 - time * 0.6) - caust_b) * 1.6;
    let rad_dir = select(vec2f(0.0), (P.xz - vec2f(148.72, -78.56)) / max(d_plunge, 0.1), d_plunge > 0.1);
    let g_wave = vec3f(ripple_gx + rad_dir.x * ring_wave * 0.45, 0.0, ripple_gz + rad_dir.y * ring_wave * 0.45);
    let N = safe_normalize(Ng - (g_wave - Ng * dot(g_wave, Ng)) * 0.48, Ng);

    let impact_foam = (1.0 - smoothstep(2.5, 7.5 + 3.5 * surge, d_plunge))
                    * smoothstep(0.38, 0.72, caust_a + ring_wave * 0.35);
    let deep_olive = vec3f(0.035, 0.165, 0.135);
    let jade_caust = vec3f(0.085, 0.30, 0.25);
    var albedo = mix(mix(deep_olive, base_albedo * 0.28, 0.25), jade_caust, caustic * 0.45);
    albedo = mix(albedo, vec3f(0.88, 0.91, 0.92), impact_foam * 0.78);
    let roughness = mix(0.045, 0.46, impact_foam * 0.72);

    return SurfaceEval(albedo, N, roughness, 0.0, 0.0, 0.0, vec3f(0.024), 0.0, vec3f(0.0));
}

fn shade_pbr_surface(
    in: VertexOut,
    base_albedo: vec3f,
    is_cooked: bool,
    dl_dx: f32,
    dl_dy: f32,
    dp_dx: vec3f,
    dp_dy: vec3f,
) -> vec4f {
    let Ng = safe_normalize(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let P = in.world_pos;
    let V = safe_normalize(u.eye_time.xyz - P, vec3f(0.0, 0.0, 1.0));
    let L = safe_normalize(u.sun_surge.xyz, vec3f(0.4, 0.8, 0.4));
    let time = u.eye_time.w;
    let surge = clamp(u.sun_surge.w, 0.0, 1.0);

    let base_rough = clamp(in.color_rough.w, 0.04, 1.0);
    let base_metal = clamp(in.metal_emissive.x, 0.0, 1.0);
    let base_emissive = max(in.metal_emissive.y, 0.0);
    let kind = in.metal_emissive.z;

    let base_luma = dot(base_albedo, vec3f(0.299, 0.587, 0.114));
    let is_basalt_rock = (kind >= 7.5 && kind < 8.5) || (!is_cooked && (
        (kind >= 2.5 && kind < 3.5 && base_luma < 0.34 && base_metal < 0.07)
        || (kind < 0.5 && base_luma < 0.21 && base_metal < 0.075)
    ));
    let is_lagoon = !is_cooked && (kind >= 5.5 && kind < 6.5)
        && base_rough < 0.16 && base_albedo.g > 0.45 && base_albedo.b > 0.45
        && base_albedo.r < 0.22 && base_emissive < 0.45;

    var surf = SurfaceEval(
        base_albedo,
        Ng,
        base_rough,
        base_metal,
        base_emissive,
        0.0,
        mix(vec3f(0.04), max(base_albedo, vec3f(0.03)), base_metal),
        0.0,
        vec3f(0.0),
    );

    if (is_basalt_rock) {
        surf = eval_basalt_rock(P, Ng, base_albedo, base_rough, base_metal, time, surge);
    } else if (kind > 0.5 && kind < 1.5) {
        // MAT_CAR_PAINT: triplanar metallic flake sparkle + clearcoat scaled by glossiness.
        let flake = noise3(P * 38.0);
        surf.albedo *= 0.94 + 0.13 * flake;
        surf.clearcoat = 0.88 * (1.0 - smoothstep(0.58, 0.88, base_rough));
    } else if (kind >= 1.5 && kind < 2.5) {
        // MAT_TIRE_RUBBER: circumferential tread grooves + dusty sidewall weathering.
        let tread = 0.84 + 0.16 * sin(in.uv.y * 46.0);
        let dust = fbm3(P * 3.5);
        surf.albedo *= tread * (0.90 + 0.16 * dust);
        surf.roughness = max(base_rough, 0.72);
    } else if (kind >= 2.5 && kind < 3.5) {
        surf = eval_concrete(P, Ng, in.uv, base_albedo, base_rough, base_metal);
    } else if (kind >= 3.5 && kind < 4.5) {
        // MAT_BRUSHED_STEEL: fine anisotropic machined grain.
        let brush = value_noise(vec2f(in.uv.x * 6.0, in.uv.y * 72.0)) * 0.65
                  + value_noise(vec2f(P.x * 18.0 + P.z * 18.0, P.y * 4.0)) * 0.35;
        surf.albedo *= 0.89 + 0.20 * brush;
        surf.roughness = clamp(base_rough + (0.5 - brush) * 0.14, 0.08, 0.55);
    } else if (kind >= 4.5 && kind < 5.5) {
        surf = eval_snow_pack(P, Ng, L, V, base_albedo, base_rough);
    } else if (is_lagoon) {
        surf = eval_lagoon_water(P, Ng, base_albedo, time, surge);
    } else if (kind >= 5.5 && kind < 6.5) {
        // MAT_EMISSIVE_TECH: harmonic HDR pulse on drone cores / headlights / UBER rails.
        let pulse = 0.88 + 0.12 * sin(time * 5.2 + P.x * 0.7 + P.z * 0.7);
        surf.emissive *= pulse;
    }

    // Mikkelsen screen-space luminance micro-normal bump for cooked GPU textures.
    if (is_cooked && !(kind >= 7.5 && kind < 8.5)) {
        let r1 = cross(dp_dy, surf.normal);
        let r2 = cross(surf.normal, dp_dx);
        let det = dot(dp_dx, r1);
        if (abs(det) > 1e-8) {
            let surf_grad = sign(det) * (dl_dx * r1 + dl_dy * r2) / max(abs(det), 1e-5);
            let sg_len = length(surf_grad);
            let clamped = select(surf_grad, surf_grad * (1.4 / max(sg_len, 1e-5)), sg_len > 1.4);
            let cam_dist = length(u.eye_time.xyz - P);
            let micro_fade = 1.0 - smoothstep(14.0, 48.0, cam_dist);
            surf.normal = safe_normalize(surf.normal - clamped * (0.26 * micro_fade), surf.normal);
        }
    }

    let N = surf.normal;
    let H = safe_normalize(L + V, N);
    let ndotv = max(dot(N, V), 1e-4);
    let ndotl = max(dot(N, L), 0.0);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let d_term = d_ggx(ndoth, surf.roughness);
    let v_term = v_smith_ggx_correlated(ndotv, max(ndotl, 1e-4), surf.roughness);
    let f_term = f_schlick(vdoth, surf.f0_override);

    let spec = (d_term * v_term) * f_term;
    let kd = (vec3f(1.0) - f_term) * (1.0 - surf.metallic);
    let diffuse = kd * surf.albedo * (1.0 / PI);

    let sun_rgb = u.sun_fog.rgb;
    var color = (diffuse + spec) * sun_rgb * ndotl;

    // Optional clearcoat lobe for glossy vehicles.
    if (surf.clearcoat > 0.01) {
        let cc_d = d_ggx(ndoth, 0.065);
        let cc_v = v_smith_ggx_correlated(ndotv, max(ndotl, 1e-4), 0.065);
        let cc_f = f_schlick(vdoth, vec3f(0.04));
        color += (cc_d * cc_v) * cc_f * sun_rgb * ndotl * surf.clearcoat;
    }

    // Sky hemisphere ambient + ground bounce + analytical IBL reflection.
    let sky_rgb = u.sky_meta.rgb;
    let fog_rgb = u.fog_ground.rgb;
    let ground_bounce = mix(
        vec3f(0.10, 0.11, 0.09),
        vec3f(0.24, 0.34, 0.52),
        select(0.0, 0.75, kind >= 4.5 && kind < 5.5),
    );
    let hemi = mix(ground_bounce, sky_rgb * 0.85, 0.5 + 0.5 * N.y);
    color += surf.albedo * (1.0 - surf.metallic * 0.85) * hemi * 0.55;
    color += surf.sss_fill * (sky_rgb * 0.55 + sun_rgb * 0.35);

    let R = reflect(-V, N);
    let env_spec = sample_env_sky(R, L, sky_rgb, fog_rgb, sun_rgb);
    let fresnel_view = f_schlick(ndotv, surf.f0_override);
    let env_strength = mix(0.88, 0.12, surf.roughness * surf.roughness);
    color += env_spec * fresnel_view * env_strength * (0.45 + 0.55 * surf.metallic + 0.45 * surf.clearcoat);

    // Crisp grazing Fresnel rim catching sun + sky.
    let rim = pow(clamp(1.0 - ndotv, 0.0, 1.0), 4.0);
    color += (sky_rgb * 0.30 + sun_rgb * 0.14 * max(dot(N, L) * 0.5 + 0.5, 0.0))
           * rim * (1.0 - surf.roughness * 0.55);

    // Snow crystal sparkle & HDR emissive glow (triggers AgX bloom in Rgba16Float).
    color += sun_rgb * surf.snow_glint;
    color += surf.albedo * surf.emissive;

    // Height-fog aerial perspective.
    color = apply_height_fog(color, P, V);
    return vec4f(encode_output(color), 1.0);
}

@fragment
fn fs_opaque(in: VertexOut) -> @location(0) vec4f {
    return shade_pbr_surface(
        in,
        max(in.color_rough.rgb, vec3f(0.0)),
        false,
        0.0,
        0.0,
        vec3f(0.0),
        vec3f(0.0),
    );
}

// ============================================================================
// 2. Translucent Multi-Stream Waterfall Curtain & Zone Sky Beacon Pipeline
// ============================================================================

@vertex
fn vs_waterfall(in: VertexIn) -> VertexOut {
    let time = u.eye_time.w;
    let surge = clamp(u.sun_surge.w, 0.0, 1.0);
    let n = safe_normalize(in.normal, vec3f(0.0, 0.0, 1.0));

    var displaced = in.pos;
    // Apply hydrodynamic 3D stream undulation & braided channel relief only to waterfall sheets (kind >= 6.5).
    if (in.metal_emissive.z >= 6.5) {
        let fall_speed = 5.5 + 8.5 * surge;
        let v = in.uv.y;
        let u_coord = in.uv.x;
        let edge_env = sin(clamp(u_coord, 0.0, 1.0) * PI);
        let wave_a = sin(v * 14.0 - time * fall_speed + u_coord * 5.0);
        let wave_b = cos(v * 26.0 - time * (fall_speed * 1.45) - u_coord * 9.0);
        let braid_bulge = (0.5 - 0.5 * cos(u_coord * 4.0 * 6.2831853)) * (0.20 + 0.14 * surge);
        let amp = (0.06 + 0.14 * surge) * edge_env * smoothstep(0.02, 0.22, v);
        displaced = in.pos + n * ((wave_a * 0.65 + wave_b * 0.35) * amp + braid_bulge * edge_env * smoothstep(0.03, 0.25, v));
    }

    let clip = u.view_proj * vec4f(displaced, 1.0);
    return VertexOut(clip, displaced, n, in.uv, in.color_rough, in.metal_emissive);
}

@fragment
fn fs_waterfall(in: VertexOut) -> @location(0) vec4f {
    let time = u.eye_time.w;
    let surge = clamp(u.sun_surge.w, 0.0, 1.0);
    let V = safe_normalize(u.eye_time.xyz - in.world_pos, vec3f(0.0, 0.0, 1.0));
    let L = safe_normalize(u.sun_surge.xyz, vec3f(0.4, 0.8, 0.4));

    // Double-sided normal orientation so fly-throughs behind the curtain shade cleanly.
    var N = safe_normalize(in.world_normal, vec3f(0.0, 0.0, 1.0));
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    let uv = in.uv;
    let base_alpha = clamp(in.metal_emissive.w, 0.0, 1.0);

    // Branch cleanly to Zone Sky Beacon volumetric light spire when material_kind < 6.5.
    if (in.metal_emissive.z < 6.5) {
        let ndotv = clamp(abs(dot(N, V)), 0.0, 1.0);
        let beam_mode = clamp(in.metal_emissive.x, 0.0, 1.0);
        // Volumetric cylindrical falloff eliminates polygonal edges on spires while keeping rings crisp.
        let vol_profile = mix(pow(ndotv, 0.90), 0.45 + 0.55 * ndotv, beam_mode);
        let base_in = smoothstep(0.0, 0.025, uv.y);
        let alt_fade = mix(pow(clamp(1.0 - uv.y, 0.0, 1.0), 1.35), 1.0, step(0.85, beam_mode));
        let scan = 0.72 + 0.28 * sin(uv.y * 36.0 - time * 5.4);
        let alpha = clamp(base_alpha * vol_profile * base_in * alt_fade * scan, 0.0, 0.92);
        if (alpha < 0.004) {
            discard;
        }
        let rad = max(in.color_rough.rgb, vec3f(0.0)) * max(in.metal_emissive.y, 1.0) * (0.78 + 0.32 * scan);
        let fogged = mix(rad, apply_height_fog(rad, in.world_pos, V), 0.35);
        return vec4f(encode_output(fogged), alpha);
    }

    let base_foam = clamp(in.metal_emissive.x, 0.0, 1.0);
    let sun_rgb = u.sun_fog.rgb;
    let sky_rgb = u.sky_meta.rgb;
    // Physically normalize irradiance by PI to match shade_pbr_surface (zero neon HDR blow-out).
    let sun_irrad = sun_rgb * (1.0 / PI);

    // 1. Braided 4-6 turbulent falling water channels with deep transparent inter-stream gaps
    //    so dark wet basalt cliff & SM_GroundRevealRock boulders show clearly behind the falls.
    let flow_vel = 1.60 + 2.40 * surge;
    let stretch_y = uv.y * (1.0 + 0.68 * uv.y);
    let warp_n = fbm2(vec2f(uv.x * 4.8 + 1.3, stretch_y * 2.4 - time * (flow_vel * 0.42))) - 0.5;
    let fine_warp = fbm2(vec2f(uv.x * 11.5 - 2.7, stretch_y * 5.2 - time * (flow_vel * 0.78))) - 0.5;
    let u_w = uv.x + warp_n * 0.11 + fine_warp * 0.045;

    let braid_primary = 0.5 - 0.5 * cos(u_w * 4.0 * 6.2831853);
    let braid_secondary = 0.5 + 0.5 * sin((u_w - 0.04) * 6.0 * 6.2831853 + warp_n * 3.2);
    let braid_turb = fbm2(vec2f(uv.x * 10.5 + 2.3, stretch_y * 3.4 - time * (flow_vel * 0.64)));

    // Carve natural upper-cascade gaps behind the two mossy crest splitter boulders (~0.29 and ~0.69).
    let crest_split_gap = (
        exp(-pow((uv.x - 0.29) * 10.5, 2.0))
        + exp(-pow((uv.x - 0.69) * 10.5, 2.0))
    ) * (1.0 - smoothstep(0.06, 0.44, uv.y));
    let ledge_1 = exp(-pow((uv.y - 0.38) * 9.5, 2.0));
    let ledge_2 = exp(-pow((uv.y - 0.71) * 9.0, 2.0));

    let stream_raw = clamp(
        braid_primary * 0.46
            + braid_secondary * 0.28
            + braid_turb * 0.42
            + (ledge_1 + ledge_2) * 0.16 * braid_turb
            + 0.14 * surge
            - crest_split_gap * 0.46,
        0.0,
        1.0,
    );
    var stream_mask = smoothstep(0.32, 0.72, stream_raw);

    // Keep low-alpha radial plunge mist puffs (hyper_draw.rs) soft & cloud-like instead of striped.
    let is_mist_puff = base_alpha < 0.70 && base_foam > 0.88;
    if (is_mist_puff) {
        let rad = length(uv * 2.0 - vec2f(1.0));
        let puff_cloud = (1.0 - smoothstep(0.20, 0.98, rad)) * (0.55 + 0.45 * braid_turb);
        stream_mask = puff_cloud;
    }

    // 2. Multi-layer accelerating whitewater foam streaks & droplet breakup.
    let uv_coarse = vec2f(uv.x * 8.5, stretch_y * 4.4 - time * flow_vel);
    let uv_mid    = vec2f(uv.x * 20.0 + 3.1, stretch_y * 10.5 - time * (flow_vel * 1.48));
    let uv_fine   = vec2f(uv.x * 44.0 - 1.7, stretch_y * 21.0 - time * (flow_vel * 2.25));

    let streak_coarse = fbm2(uv_coarse);
    let streak_mid    = fbm2(uv_mid);
    let streak_fine   = value_noise(uv_fine);

    // Finite-difference normal perturbation for sunlit whitewater turbulence & stream ribs.
    let eps = 0.032;
    let h_u = fbm2(uv_mid + vec2f(eps, 0.0)) - streak_mid;
    let h_v = fbm2(uv_mid + vec2f(0.0, eps)) - streak_mid;
    let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.94);
    let T = safe_normalize(cross(up_ref, N), vec3f(1.0, 0.0, 0.0));
    let B = safe_normalize(cross(N, T), vec3f(0.0, 1.0, 0.0));
    let ripple_strength = 0.58 + 0.42 * surge;
    let braid_slope = -sin(u_w * 4.0 * 6.2831853) * 0.14;
    let Np = safe_normalize(N + (T * (h_u + braid_slope) + B * h_v) * (ripple_strength * 4.2), N);

    // Combine aerated foam cores: crest spill + rock-ledge shatter + turbulent foam streaks.
    let lip_crest = 1.0 - smoothstep(0.02, 0.18, uv.y);
    let streak_comb = streak_coarse * 0.46 + streak_mid * 0.34 + streak_fine * 0.20;
    let foam_mask = clamp(
        smoothstep(0.28 - 0.12 * surge, 0.72, streak_comb + base_foam * 0.36 + (ledge_1 + ledge_2) * 0.28 + lip_crest * 0.24)
            * (0.35 + 0.65 * stream_mask)
            + select(0.0, 0.85, is_mist_puff),
        0.0,
        1.0,
    );

    // 3. Real sunlit aerated whitewater shading (directional sunlight + cool sky ambient +
    //    subtle subsurface turquoise ONLY in thin aerated stream edges; max linear albedo ~0.92).
    let ndotl = max(dot(Np, L), 0.0);
    let wrap_ndotl = clamp(dot(Np, L) * 0.5 + 0.5, 0.0, 1.0);
    let ndotv = max(dot(Np, V), 1e-4);
    let sky_amb = mix(vec3f(0.08, 0.11, 0.13), sky_rgb * 0.44, 0.5 + 0.5 * Np.y);

    // Deep slate-emerald water core & subtle turquoise SSS strictly on thin translucent fringes.
    let core_deep = vec3f(0.05, 0.15, 0.16);
    let core_thin = vec3f(0.13, 0.38, 0.39);
    let thin_edge = stream_mask * (1.0 - smoothstep(0.42, 0.88, foam_mask)) * (1.0 - stream_mask * 0.45);
    let sss_dir = safe_normalize(-L + Np * 0.35, -L);
    let sss_trans = pow(max(dot(V, sss_dir), 0.0), 3.0);

    var water_rgb = mix(core_deep, core_thin, streak_coarse * 0.65)
                  * (sky_amb + sun_irrad * (0.20 + 0.80 * ndotl));
    water_rgb += vec3f(0.10, 0.34, 0.34) * sun_irrad * (thin_edge * (0.16 + 0.62 * sss_trans));

    // Sunlit aerated whitewater foam (max linear albedo <= 0.92, zero neon emissive).
    let foam_albedo = mix(
        vec3f(0.74, 0.80, 0.83),
        vec3f(0.90, 0.92, 0.91),
        smoothstep(0.35, 0.92, foam_mask),
    );
    let foam_rgb = foam_albedo * (sky_amb * 1.15 + sun_irrad * (0.16 * wrap_ndotl + 0.94 * ndotl));

    var color = mix(water_rgb, foam_rgb, foam_mask);

    // Subtle sunlit specular highlights on wet droplets & restrained Fresnel sky reflection.
    let H = safe_normalize(L + V, Np);
    let ndoth = max(dot(Np, H), 0.0);
    let spec_broad = pow(ndoth, 48.0) * 0.22 * ndotl;
    let sparkle = pow(ndoth, 190.0) * smoothstep(0.55, 0.92, streak_fine) * 0.72 * ndotl;
    let fresnel = 0.02 + 0.98 * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
    color += sun_irrad * (spec_broad + sparkle) + sky_rgb * (0.15 * fresnel * (1.0 - foam_mask * 0.75));

    // Blend bottom plunge zone softly toward sunlit whitewater mist before alpha fades to 0.0.
    let mist_zone = smoothstep(0.68, 0.98, uv.y);
    let mist_billow = fbm2(vec2f(uv.x * 5.2 + time * 0.18, uv.y * 3.4 - time * 0.58));
    let mist_albedo = vec3f(0.84, 0.88, 0.90);
    let mist_rgb = mist_albedo * (sky_amb * 1.18 + sun_irrad * (0.28 + 0.65 * wrap_ndotl));
    color = mix(color, mist_rgb, mist_zone * mist_billow * 0.45);

    // 4. Feather top crest, side edges, and bottom plunge impact smoothly to 0.0 alpha
    //    (zero hard rectangular border + full transparency in inter-stream gaps).
    let edge_noise = (fbm2(vec2f(uv.x * 14.0, stretch_y * 6.0 - time * flow_vel)) - 0.5) * 0.10;
    let edge_x = smoothstep(0.0, 0.16, uv.x + edge_noise)
               * (1.0 - smoothstep(0.84, 1.0, uv.x + edge_noise))
               * smoothstep(0.0, 0.03, uv.x)
               * (1.0 - smoothstep(0.97, 1.0, uv.x));
    let top_fade = select(smoothstep(0.0, 0.04, uv.y), smoothstep(0.0, 0.22, uv.y), is_mist_puff);
    let bottom_fade = 1.0 - smoothstep(0.76, 0.99, uv.y);
    let body_density = mix(0.45, 0.96, foam_mask);
    let alpha = clamp(
        base_alpha * edge_x * top_fade * bottom_fade * stream_mask * body_density,
        0.0,
        0.94,
    );
    if (alpha < 0.004) {
        discard;
    }

    color = apply_height_fog(color, in.world_pos, V);
    return vec4f(encode_output(color), alpha);
}
"#;

const COOKED_PROPS_WGSL_EXT: &str = r#"
@group(1) @binding(0) var<uniform> cooked_inst: CookedInstanceUniform;
@group(2) @binding(0) var cooked_tex: texture_2d<f32>;
@group(2) @binding(1) var cooked_sampler: sampler;

@vertex
fn vs_cooked(in: VertexIn) -> VertexOut {
    let world_pos = (cooked_inst.model * vec4f(in.pos, 1.0)).xyz;
    let n = safe_normalize((cooked_inst.model * vec4f(in.normal, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let clip = u.view_proj * vec4f(world_pos, 1.0);
    let tint = select(
        in.color_rough.rgb * cooked_inst.tint_meta.rgb,
        in.color_rough.rgb,
        cooked_inst.tint_meta.x < 0.0,
    );
    let mat_kind = select(
        in.metal_emissive.z,
        cooked_inst.tint_meta.w,
        cooked_inst.tint_meta.w >= 0.0,
    );
    return VertexOut(
        clip,
        world_pos,
        n,
        in.uv,
        vec4f(tint, in.color_rough.w),
        vec4f(in.metal_emissive.xy, mat_kind, in.metal_emissive.w),
    );
}

@fragment
fn fs_cooked(in: VertexOut) -> @location(0) vec4f {
    let tex_sample = textureSample(cooked_tex, cooked_sampler, in.uv);
    let tex_luma = dot(tex_sample.rgb, vec3f(0.299, 0.587, 0.114));
    let dl_dx = dpdx(tex_luma);
    let dl_dy = dpdy(tex_luma);
    let dp_dx = dpdx(in.world_pos);
    let dp_dy = dpdy(in.world_pos);
    return shade_pbr_surface(
        in,
        max(in.color_rough.rgb * tex_sample.rgb, vec3f(0.0)),
        true,
        dl_dx,
        dl_dy,
        dp_dx,
        dp_dy,
    );
}
"#;

/// Dual-pipeline GPU 3D world-props & translucent waterfall curtain renderer for Fernbank.
#[derive(Debug)]
pub struct FernbankWorldPropsPass {
    color_format: TextureFormat,
    opaque_pipe: RenderPipeline,
    cooked_pipe: RenderPipeline,
    waterfall_pipe: RenderPipeline,
    uniform_buf: Buffer,
    bind_group: BindGroup,
    cooked_inst_bgl: BindGroupLayout,
    cooked_inst_buf: Buffer,
    cooked_inst_bg: BindGroup,
    cooked_inst_cap: usize,
    cooked_inst_stride: usize,
    cooked_inst_staging: Vec<u8>,
    cooked_tex_bgl: BindGroupLayout,
    cooked_sampler: Sampler,
    fallback_tex_bg: Arc<BindGroup>,
    pending_tex_uploads: Vec<PendingTexUpload>,
    cooked_instances: Vec<CookedDrawInstance>,
    cooked_library: Option<Box<CookedGpuLibrary>>,
    static_opaque_vb: Buffer,
    static_opaque_vb_cap: usize,
    static_opaque_verts: Vec<PropVertex>,
    static_opaque_dirty: bool,
    opaque_vb: Buffer,
    opaque_vb_cap: usize,
    waterfall_vb: Buffer,
    waterfall_vb_cap: usize,
    opaque_verts: Vec<PropVertex>,
    waterfall_verts: Vec<PropVertex>,
    fog_density: f32,
    ground_y: f32,
}

impl FernbankWorldPropsPass {
    /// Compile `FERNBANK_WORLD_PROPS_WGSL` and build both `opaque_pipe` and `waterfall_pipe`
    /// targeting `color_format` (typically `TextureFormat::Rgba16Float`) + `depth_format` (`Depth32Float`).
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        depth_format: TextureFormat,
    ) -> Result<Self, String> {
        let guard = device.push_error_scope(ErrorFilter::Validation);

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Fernbank world props & waterfall shader"),
            source: ShaderSource::Wgsl(FERNBANK_WORLD_PROPS_WGSL.into()),
        });
        let cooked_wgsl = format!("{FERNBANK_WORLD_PROPS_WGSL}\n{COOKED_PROPS_WGSL_EXT}");
        let cooked_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Fernbank cooked props textured shader"),
            source: ShaderSource::Wgsl(cooked_wgsl.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Fernbank world props bind group layout"),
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

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Fernbank world props pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let cooked_inst_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Fernbank cooked instance bind group layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<CookedInstanceUniform>() as u64
                    ),
                },
                count: None,
            }],
        });

        let cooked_tex_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Fernbank cooked albedo texture bind group layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let cooked_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Fernbank cooked props pipeline layout"),
            bind_group_layouts: &[
                Some(&bind_group_layout),
                Some(&cooked_inst_bgl),
                Some(&cooked_tex_bgl),
            ],
            immediate_size: 0,
        });

        let opaque_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank world props opaque PBR pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs_opaque"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs_opaque"),
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                front_face: FrontFace::Ccw,
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Less),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cooked_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank cooked FPSKIN01 opaque PBR pipeline"),
            layout: Some(&cooked_pipeline_layout),
            vertex: VertexState {
                module: &cooked_module,
                entry_point: Some("vs_cooked"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &cooked_module,
                entry_point: Some("fs_cooked"),
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                front_face: FrontFace::Ccw,
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Less),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let waterfall_pipe = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Fernbank translucent waterfall curtain pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs_waterfall"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs_waterfall"),
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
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

        let uniform_buf = device.create_buffer(&BufferDescriptor {
            label: Some("Fernbank world props uniform"),
            size: std::mem::size_of::<WorldPropsUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Fernbank world props bind group"),
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let align = (device.limits().min_uniform_buffer_offset_alignment as usize).max(32);
        let cooked_inst_stride =
            std::mem::size_of::<CookedInstanceUniform>().div_ceil(align) * align;
        let (cooked_inst_buf, cooked_inst_bg) = create_cooked_inst_buffer(
            device,
            &cooked_inst_bgl,
            INITIAL_COOKED_INST_CAPACITY,
            cooked_inst_stride,
        );

        let cooked_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("Fernbank cooked albedo sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let fallback_mips = Arc::new(DecodedMipTexture {
            width: 1,
            height: 1,
            mip_levels: vec![vec![255, 255, 255, 255]],
        });
        let (fallback_tex, fallback_tex_bg) = create_cooked_gpu_texture(
            device,
            &cooked_tex_bgl,
            &cooked_sampler,
            "Fernbank cooked 1x1 white fallback albedo",
            1,
            1,
            1,
        );
        let fallback_tex_bg = Arc::new(fallback_tex_bg);
        let pending_tex_uploads = vec![PendingTexUpload {
            texture: fallback_tex,
            mips: fallback_mips,
        }];

        let static_opaque_vb = create_vertex_buffer(
            device,
            "Fernbank world props static opaque VB",
            INITIAL_OPAQUE_VERTEX_CAPACITY,
        );
        let opaque_vb = create_vertex_buffer(
            device,
            "Fernbank world props opaque VB",
            INITIAL_OPAQUE_VERTEX_CAPACITY,
        );
        let waterfall_vb = create_vertex_buffer(
            device,
            "Fernbank world props waterfall VB",
            INITIAL_WATERFALL_VERTEX_CAPACITY,
        );

        Ok(Self {
            color_format,
            opaque_pipe,
            cooked_pipe,
            waterfall_pipe,
            uniform_buf,
            bind_group,
            cooked_inst_bgl,
            cooked_inst_buf,
            cooked_inst_bg,
            cooked_inst_cap: INITIAL_COOKED_INST_CAPACITY,
            cooked_inst_stride,
            cooked_inst_staging: Vec::new(),
            cooked_tex_bgl,
            cooked_sampler,
            fallback_tex_bg,
            pending_tex_uploads,
            cooked_instances: Vec::with_capacity(INITIAL_COOKED_INST_CAPACITY),
            cooked_library: None,
            static_opaque_vb,
            static_opaque_vb_cap: INITIAL_OPAQUE_VERTEX_CAPACITY,
            static_opaque_verts: Vec::with_capacity(INITIAL_OPAQUE_VERTEX_CAPACITY),
            static_opaque_dirty: false,
            opaque_vb,
            opaque_vb_cap: INITIAL_OPAQUE_VERTEX_CAPACITY,
            waterfall_vb,
            waterfall_vb_cap: INITIAL_WATERFALL_VERTEX_CAPACITY,
            opaque_verts: Vec::with_capacity(INITIAL_OPAQUE_VERTEX_CAPACITY),
            waterfall_verts: Vec::with_capacity(INITIAL_WATERFALL_VERTEX_CAPACITY),
            fog_density: 0.0022,
            ground_y: 0.0,
        })
    }

    /// Load and upload all available cooked `FPSKIN01` `.fpa` and FluidFlux `FPUE5MSH` `.fpm`
    /// meshes and their full-resolution mipmapped `Rgba8UnormSrgb` albedo textures onto the GPU.
    ///
    /// Returns the number of cooked models uploaded. Missing or invalid files are skipped cleanly
    /// so procedural fallback meshes and the 1×1 white texture fallback remain active.
    pub fn load_cooked_props_from_dir(&mut self, device: &Device, props_dir: &Path) -> usize {
        if !props_dir.is_dir() {
            return 0;
        }
        let cpu_lib = load_or_get_cooked_cpu_library(props_dir);

        let mut tex_bgs: HashMap<Arc<str>, Arc<BindGroup>> =
            HashMap::with_capacity(cpu_lib.textures.len());
        for (name, mips) in &cpu_lib.textures {
            let (texture, bg) = create_cooked_gpu_texture(
                device,
                &self.cooked_tex_bgl,
                &self.cooked_sampler,
                name.as_ref(),
                mips.width,
                mips.height,
                mips.mip_levels.len() as u32,
            );
            tex_bgs.insert(Arc::clone(name), Arc::new(bg));
            self.pending_tex_uploads.push(PendingTexUpload {
                texture,
                mips: Arc::clone(mips),
            });
        }

        let mut gpu_meshes = HashMap::with_capacity(cpu_lib.meshes.len());
        for (&id, mesh) in &cpu_lib.meshes {
            if mesh.positions.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let verts: Vec<PropVertex> = (0..mesh.positions.len())
                .map(|vi| {
                    PropVertex::new(
                        Vec3::from_array(mesh.positions[vi]),
                        Vec3::from_array(mesh.normals[vi]),
                        mesh.uvs[vi],
                        mesh.colors[vi],
                        mesh.roughness[vi],
                        mesh.metallic[vi],
                        mesh.emissive[vi],
                        mesh.material_kinds[vi],
                        1.0,
                    )
                })
                .collect();
            let vb = device.create_buffer_init(&BufferInitDescriptor {
                label: Some(id.filename()),
                contents: bytemuck::cast_slice(&verts),
                usage: BufferUsages::VERTEX,
            });
            let ib = device.create_buffer_init(&BufferInitDescriptor {
                label: Some(id.filename()),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: BufferUsages::INDEX,
            });

            let tex_keys = cpu_lib.submesh_tex_keys.get(&id);
            let mut gpu_submeshes: Vec<(Option<Arc<str>>, CookedGpuSubmesh)> =
                Vec::with_capacity(mesh.submeshes.len());
            for (si, sub) in mesh.submeshes.iter().enumerate() {
                let count = sub.index_range.len() as u32;
                if count == 0 {
                    continue;
                }
                let start = sub.index_range.start as u32;
                let key = tex_keys
                    .and_then(|keys| keys.get(si))
                    .and_then(|opt| opt.as_ref())
                    .cloned();
                let bg = key
                    .as_ref()
                    .and_then(|k| tex_bgs.get(k))
                    .cloned()
                    .unwrap_or_else(|| Arc::clone(&self.fallback_tex_bg));

                if let Some((prev_key, prev_sub)) = gpu_submeshes.last_mut()
                    && *prev_key == key
                    && prev_sub.index_start + prev_sub.index_count == start
                {
                    prev_sub.index_count += count;
                    continue;
                }
                gpu_submeshes.push((
                    key,
                    CookedGpuSubmesh {
                        index_start: start,
                        index_count: count,
                        tex_bg: bg,
                    },
                ));
            }
            let submeshes = if gpu_submeshes.is_empty() {
                vec![CookedGpuSubmesh {
                    index_start: 0,
                    index_count: mesh.indices.len() as u32,
                    tex_bg: Arc::clone(&self.fallback_tex_bg),
                }]
            } else {
                gpu_submeshes.into_iter().map(|(_, sub)| sub).collect()
            };

            gpu_meshes.insert(id, CookedGpuMesh { vb, ib, submeshes });
        }
        let count = gpu_meshes.len();
        if count > 0 {
            self.cooked_library = Some(Box::new(CookedGpuLibrary { meshes: gpu_meshes }));
        }
        count
    }

    /// Returns `true` when `id` has been loaded from a real `.fpa` binary onto the GPU.
    #[inline]
    #[must_use]
    pub fn has_cooked_mesh(&self, id: CookedMeshId) -> bool {
        self.cooked_library
            .as_ref()
            .is_some_and(|lib| lib.meshes.contains_key(&id))
    }

    /// Total number of cooked `.fpa` meshes uploaded onto the GPU.
    #[inline]
    #[must_use]
    pub fn cooked_mesh_count(&self) -> usize {
        self.cooked_library
            .as_ref()
            .map_or(0, |lib| lib.meshes.len())
    }

    /// Queue a zero-copy GPU-resident cooked `.fpa` mesh instance with world transform `model`.
    pub fn push_cooked_instance(
        &mut self,
        id: CookedMeshId,
        model: Mat4,
        tint_override: Option<[f32; 3]>,
        mat_kind_override: Option<f32>,
    ) -> bool {
        if !self.has_cooked_mesh(id) || !model.is_finite() {
            return false;
        }
        let tint_rgb = tint_override.unwrap_or([-1.0, -1.0, -1.0]);
        let mat_w = mat_kind_override.unwrap_or(-1.0);
        self.cooked_instances.push(CookedDrawInstance {
            id,
            uniform: CookedInstanceUniform {
                model: model.to_cols_array_2d(),
                tint_meta: [tint_rgb[0], tint_rgb[1], tint_rgb[2], mat_w],
            },
        });
        true
    }

    /// Push a [`CookedPropMesh`] directly into the dynamic `opaque_verts` staging buffer.
    pub fn push_cooked_mesh(
        &mut self,
        mesh: &CookedPropMesh,
        model: Mat4,
        tint_override: Option<[f32; 3]>,
        mat_kind_override: Option<f32>,
    ) {
        if mesh.positions.is_empty() || mesh.indices.len() < 3 || !model.is_finite() {
            return;
        }
        let nmat = Mat3::from_mat4(model);
        let mk_vert = |vi: usize| {
            let p = model.transform_point3(Vec3::from_array(mesh.positions[vi]));
            let n = (nmat * Vec3::from_array(mesh.normals[vi]))
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let col = tint_override.unwrap_or(mesh.colors[vi]);
            let mat_kind = mat_kind_override.unwrap_or(mesh.material_kinds[vi]);
            PropVertex::new(
                p,
                n,
                mesh.uvs[vi],
                col,
                mesh.roughness[vi],
                mesh.metallic[vi],
                mesh.emissive[vi],
                mat_kind,
                1.0,
            )
        };
        for tri in mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= mesh.positions.len()
                || i1 >= mesh.positions.len()
                || i2 >= mesh.positions.len()
            {
                continue;
            }
            self.push_opaque_triangle(mk_vert(i0), mk_vert(i1), mk_vert(i2));
        }
    }

    /// Configure aerial height-fog density and sea/ground reference altitude in meters.
    pub fn set_fog_params(&mut self, fog_density: f32, ground_y: f32) {
        if fog_density.is_finite() {
            self.fog_density = fog_density.clamp(0.0, 0.05);
        }
        if ground_y.is_finite() {
            self.ground_y = ground_y;
        }
    }

    /// Clear staged dynamic opaque and waterfall vertices for the next frame while retaining
    /// heap capacity and keeping the resident static opaque geometry cache intact.
    #[inline]
    pub fn clear(&mut self) {
        self.opaque_verts.clear();
        self.waterfall_verts.clear();
        self.cooked_instances.clear();
    }

    /// Promote all currently staged `opaque_verts` into the GPU-resident static geometry cache
    /// (`static_opaque_verts`) and mark it for one-time upload on the next draw.
    ///
    /// Subsequent frames can call [`Self::clear`] and push only dynamic entities (enemies,
    /// vehicles, wildlife, 1P viewmodel) without re-uploading static walls, ramps, or rails.
    pub fn commit_static_opaque(&mut self) {
        self.static_opaque_verts.clear();
        self.static_opaque_verts.append(&mut self.opaque_verts);
        self.static_opaque_dirty = true;
    }

    /// Clear the GPU-resident static opaque geometry cache (e.g. on zone transition).
    #[inline]
    pub fn clear_static_opaque(&mut self) {
        self.static_opaque_verts.clear();
        self.static_opaque_dirty = false;
    }

    /// Returns `true` when static opaque geometry is cached for zero-reupload rendering.
    #[inline]
    pub fn has_static_opaque(&self) -> bool {
        !self.static_opaque_verts.is_empty()
    }

    /// Number of cached static opaque vertices resident on the GPU.
    #[inline]
    pub fn static_opaque_vertex_count(&self) -> usize {
        self.static_opaque_verts.len()
    }

    /// Current GPU vertex buffer capacity for cached static opaque geometry.
    #[inline]
    pub fn static_opaque_buffer_capacity(&self) -> usize {
        self.static_opaque_vb_cap
    }

    /// Number of staged opaque prop vertices queued for this frame.
    #[inline]
    pub fn opaque_vertex_count(&self) -> usize {
        self.opaque_verts.len()
    }

    /// Read-only slice of staged opaque prop vertices queued for this frame.
    #[inline]
    pub fn opaque_vertices(&self) -> &[PropVertex] {
        &self.opaque_verts
    }

    /// Number of staged translucent waterfall vertices queued for this frame.
    #[inline]
    pub fn waterfall_vertex_count(&self) -> usize {
        self.waterfall_verts.len()
    }

    /// Current GPU vertex buffer capacity for opaque props.
    #[inline]
    pub fn opaque_buffer_capacity(&self) -> usize {
        self.opaque_vb_cap
    }

    /// Current GPU vertex buffer capacity for translucent waterfall geometry.
    #[inline]
    pub fn waterfall_buffer_capacity(&self) -> usize {
        self.waterfall_vb_cap
    }

    /// Push a single CCW opaque triangle.
    #[inline]
    pub fn push_opaque_triangle(&mut self, a: PropVertex, b: PropVertex, c: PropVertex) {
        self.opaque_verts.push(a);
        self.opaque_verts.push(b);
        self.opaque_verts.push(c);
    }

    /// Push a CCW opaque quad `(a, b, c, d)` split into `(a, b, c)` and `(a, c, d)`.
    #[inline]
    pub fn push_opaque_quad(&mut self, a: PropVertex, b: PropVertex, c: PropVertex, d: PropVertex) {
        self.push_opaque_triangle(a, b, c);
        self.push_opaque_triangle(a, c, d);
    }

    /// Push an oriented 3D PBR box (12 triangles, 36 vertices, strictly CCW outward normals).
    ///
    /// Used for deformable vehicle chassis segments, detached crash debris, concrete barriers,
    /// Voyager tactical cover walls, and arena structures.
    #[allow(clippy::too_many_arguments)]
    pub fn push_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rot: Quat,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let hx = half_extents.x.abs().max(1e-4);
        let hy = half_extents.y.abs().max(1e-4);
        let hz = half_extents.z.abs().max(1e-4);
        let q = rot.normalize();

        let p = |x: f32, y: f32, z: f32| center + q * Vec3::new(x, y, z);
        let faces: [([Vec3; 4], Vec3); 6] = [
            // +Z front
            (
                [
                    p(-hx, -hy, hz),
                    p(hx, -hy, hz),
                    p(hx, hy, hz),
                    p(-hx, hy, hz),
                ],
                q * Vec3::Z,
            ),
            // -Z back
            (
                [
                    p(hx, -hy, -hz),
                    p(-hx, -hy, -hz),
                    p(-hx, hy, -hz),
                    p(hx, hy, -hz),
                ],
                q * Vec3::NEG_Z,
            ),
            // +X right
            (
                [
                    p(hx, -hy, hz),
                    p(hx, -hy, -hz),
                    p(hx, hy, -hz),
                    p(hx, hy, hz),
                ],
                q * Vec3::X,
            ),
            // -X left
            (
                [
                    p(-hx, -hy, -hz),
                    p(-hx, -hy, hz),
                    p(-hx, hy, hz),
                    p(-hx, hy, -hz),
                ],
                q * Vec3::NEG_X,
            ),
            // +Y top
            (
                [
                    p(-hx, hy, hz),
                    p(hx, hy, hz),
                    p(hx, hy, -hz),
                    p(-hx, hy, -hz),
                ],
                q * Vec3::Y,
            ),
            // -Y bottom
            (
                [
                    p(-hx, -hy, -hz),
                    p(hx, -hy, -hz),
                    p(hx, -hy, hz),
                    p(-hx, -hy, hz),
                ],
                q * Vec3::NEG_Y,
            ),
        ];

        const UVS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (corners, normal) in faces {
            let v0 = PropVertex::new(
                corners[0],
                normal,
                UVS[0],
                color,
                roughness,
                metallic,
                emissive,
                material_kind,
                1.0,
            );
            let v1 = PropVertex::new(
                corners[1],
                normal,
                UVS[1],
                color,
                roughness,
                metallic,
                emissive,
                material_kind,
                1.0,
            );
            let v2 = PropVertex::new(
                corners[2],
                normal,
                UVS[2],
                color,
                roughness,
                metallic,
                emissive,
                material_kind,
                1.0,
            );
            let v3 = PropVertex::new(
                corners[3],
                normal,
                UVS[3],
                color,
                roughness,
                metallic,
                emissive,
                material_kind,
                1.0,
            );
            self.push_opaque_quad(v0, v1, v2, v3);
        }
    }

    /// Push an oriented 3D wedge / stunt ramp (8 triangles, 24 vertices, CCW outward normals).
    ///
    /// Slopes upward from the low entry lip at local `-Z` (`y = -hy`) to the high launch lip
    /// at local `+Z` (`y = +hy`). Ideal for CitySample stunt ramps, X-Tricky snow kickers,
    /// and Skate3 launch wedges.
    #[allow(clippy::too_many_arguments)]
    pub fn push_ramp(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rot: Quat,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let hx = half_extents.x.abs().max(1e-4);
        let hy = half_extents.y.abs().max(1e-4);
        let hz = half_extents.z.abs().max(1e-4);
        let q = rot.normalize();
        let p = |x: f32, y: f32, z: f32| center + q * Vec3::new(x, y, z);

        // 6 wedge corners:
        // Low entry lip (-Z, -Y)
        let lb_low = p(-hx, -hy, -hz);
        let rb_low = p(hx, -hy, -hz);
        // High launch back bottom (+Z, -Y)
        let lb_high = p(-hx, -hy, hz);
        let rb_high = p(hx, -hy, hz);
        // High launch lip (+Z, +Y)
        let lt_high = p(-hx, hy, hz);
        let rt_high = p(hx, hy, hz);

        let mk = |pos: Vec3, n: Vec3, uv: [f32; 2]| {
            PropVertex::new(
                pos,
                n,
                uv,
                color,
                roughness,
                metallic,
                emissive,
                material_kind,
                1.0,
            )
        };

        // 1. Sloped launch deck: normal points upward & toward -Z.
        let slope_n = q * Vec3::new(0.0, hz, -hy).normalize();
        self.push_opaque_quad(
            mk(lb_low, slope_n, [0.0, 0.0]),
            mk(lt_high, slope_n, [0.0, 1.0]),
            mk(rt_high, slope_n, [1.0, 1.0]),
            mk(rb_low, slope_n, [1.0, 0.0]),
        );

        // 2. Vertical +Z back wall.
        let back_n = q * Vec3::Z;
        self.push_opaque_quad(
            mk(lb_high, back_n, [0.0, 0.0]),
            mk(rb_high, back_n, [1.0, 0.0]),
            mk(rt_high, back_n, [1.0, 1.0]),
            mk(lt_high, back_n, [0.0, 1.0]),
        );

        // 3. Flat -Y bottom face.
        let bot_n = q * Vec3::NEG_Y;
        self.push_opaque_quad(
            mk(lb_low, bot_n, [0.0, 0.0]),
            mk(rb_low, bot_n, [1.0, 0.0]),
            mk(rb_high, bot_n, [1.0, 1.0]),
            mk(lb_high, bot_n, [0.0, 1.0]),
        );

        // 4. +X right triangular cheek.
        let right_n = q * Vec3::X;
        self.push_opaque_triangle(
            mk(rb_low, right_n, [0.0, 0.0]),
            mk(rt_high, right_n, [1.0, 1.0]),
            mk(rb_high, right_n, [1.0, 0.0]),
        );

        // 5. -X left triangular cheek.
        let left_n = q * Vec3::NEG_X;
        self.push_opaque_triangle(
            mk(lb_low, left_n, [0.0, 0.0]),
            mk(lb_high, left_n, [1.0, 0.0]),
            mk(lt_high, left_n, [1.0, 1.0]),
        );
    }

    /// Push an oriented 3D cylinder aligned along its local `Y` axis (`±half_length`)
    /// with smooth radial barrel normals and flat top/bottom caps.
    ///
    /// Used for vehicle wheels, Skate3 brushed-steel/UBER grind rails, Voyager circular steel
    /// targets, and hovering drone housings.
    #[allow(clippy::too_many_arguments)]
    pub fn push_cylinder(
        &mut self,
        center: Vec3,
        radius: f32,
        half_length: f32,
        rot: Quat,
        segments: u32,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let r = radius.abs().max(1e-4);
        let hl = half_length.abs().max(1e-4);
        let segs = segments.clamp(6, 48);
        let q = rot.normalize();

        let top_center = center + q * Vec3::new(0.0, hl, 0.0);
        let bot_center = center + q * Vec3::new(0.0, -hl, 0.0);
        let top_n = q * Vec3::Y;
        let bot_n = q * Vec3::NEG_Y;

        let mk = |pos: Vec3, n: Vec3, uv: [f32; 2]| {
            PropVertex::new(
                pos,
                n,
                uv,
                color,
                roughness,
                metallic,
                emissive,
                material_kind,
                1.0,
            )
        };

        for i in 0..segs {
            let u0 = (i as f32) / (segs as f32);
            let u1 = ((i + 1) as f32) / (segs as f32);
            let a0 = u0 * TAU;
            let a1 = u1 * TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            // Local radial vectors (CCW around +Y when viewed from +Y: angle increases from +X toward -Z).
            let r0_local = Vec3::new(c0, 0.0, -s0);
            let r1_local = Vec3::new(c1, 0.0, -s1);
            let n0 = q * r0_local;
            let n1 = q * r1_local;

            let p0_bot = bot_center + n0 * r;
            let p1_bot = bot_center + n1 * r;
            let p0_top = top_center + n0 * r;
            let p1_top = top_center + n1 * r;

            // Barrel quad (CCW outward).
            self.push_opaque_quad(
                mk(p0_bot, n0, [u0, 0.0]),
                mk(p1_bot, n1, [u1, 0.0]),
                mk(p1_top, n1, [u1, 1.0]),
                mk(p0_top, n0, [u0, 1.0]),
            );

            // Top cap triangle (+Y outward).
            self.push_opaque_triangle(
                mk(top_center, top_n, [0.5, 0.5]),
                mk(p0_top, top_n, [0.5 + 0.5 * c0, 0.5 - 0.5 * s0]),
                mk(p1_top, top_n, [0.5 + 0.5 * c1, 0.5 - 0.5 * s1]),
            );

            // Bottom cap triangle (-Y outward).
            self.push_opaque_triangle(
                mk(bot_center, bot_n, [0.5, 0.5]),
                mk(p1_bot, bot_n, [0.5 + 0.5 * c1, 0.5 - 0.5 * s1]),
                mk(p0_bot, bot_n, [0.5 + 0.5 * c0, 0.5 - 0.5 * s0]),
            );
        }
    }

    /// Convenience helper: push a cylindrical grind rail or strut connecting `start` to `end`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_rail(
        &mut self,
        start: Vec3,
        end: Vec3,
        radius: f32,
        segments: u32,
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        material_kind: f32,
    ) {
        let delta = end - start;
        let len = delta.length();
        if len < 1e-4 {
            return;
        }
        let dir = delta / len;
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        self.push_cylinder(
            (start + end) * 0.5,
            radius,
            len * 0.5,
            rot,
            segments,
            color,
            roughness,
            metallic,
            emissive,
            material_kind,
        );
    }

    /// Push a segmented 3D glowing ground ring (e.g. for enemy combat telegraph & parry cues).
    #[allow(clippy::too_many_arguments)]
    pub fn push_ground_ring(
        &mut self,
        center: Vec3,
        radius: f32,
        tube_radius: f32,
        segments: u32,
        color: [f32; 3],
        emissive: f32,
    ) {
        let r = radius.abs().max(0.05);
        let segs = segments.clamp(8, 32);
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * TAU;
            let p0 = center + Vec3::new(a0.cos() * r, 0.0, a0.sin() * r);
            let p1 = center + Vec3::new(a1.cos() * r, 0.0, a1.sin() * r);
            self.push_rail(
                p0,
                p1,
                tube_radius.max(0.008),
                6,
                color,
                0.22,
                0.15,
                emissive,
                if emissive > 0.05 {
                    material_kind::EMISSIVE_TECH
                } else {
                    material_kind::BRUSHED_STEEL
                },
            );
        }
    }

    /// Push only the 3D ground telegraph ring and forward-facing chevron for
    /// an enemy (used when the enemy body is rendered as a skinned `HyperActor`).
    pub fn push_ground_telegraph_ring(
        &mut self,
        world_pos: Vec3,
        facing_yaw: f32,
        archetype: EnemyModelArchetype,
        state: EnemyTelegraphState,
        time_s: f32,
    ) {
        let yaw = if facing_yaw.is_finite() {
            facing_yaw
        } else {
            0.0
        };
        let t = if time_s.is_finite() { time_s } else { 0.0 };
        let base_rot = Quat::from_rotation_y(yaw);
        let ring_radius = match archetype {
            EnemyModelArchetype::BanditRaider => 0.88,
            EnemyModelArchetype::ShieldSentinel => 1.08,
            EnemyModelArchetype::WildWolf => 0.78,
            EnemyModelArchetype::CoastalStalker => 0.86,
        };
        let (telegraph_color, telegraph_emissive) = match state {
            EnemyTelegraphState::Patrol => ([0.95, 0.56, 0.14], 1.15),
            EnemyTelegraphState::Windup => {
                let pulse = 0.5 + 0.5 * (t * 14.0).sin();
                ([1.0, 0.12, 0.10], 2.8 + 3.0 * pulse)
            }
            EnemyTelegraphState::Staggered => {
                let pulse = 0.5 + 0.5 * (t * 18.0).sin();
                ([0.14, 0.92, 1.0], 2.6 + 2.4 * pulse)
            }
            EnemyTelegraphState::Defeated => ([0.24, 0.26, 0.29], 0.0),
        };

        let ring_center = world_pos + Vec3::new(0.0, 0.03, 0.0);
        self.push_ground_ring(
            ring_center,
            ring_radius,
            if state == EnemyTelegraphState::Windup {
                0.030
            } else {
                0.022
            },
            16,
            telegraph_color,
            telegraph_emissive,
        );
        if state != EnemyTelegraphState::Defeated {
            let fwd = base_rot * Vec3::NEG_Z;
            let right = base_rot * Vec3::X;
            let tip = ring_center + fwd * (ring_radius + 0.18);
            let wing_l = ring_center + fwd * (ring_radius - 0.04) - right * 0.14;
            let wing_r = ring_center + fwd * (ring_radius - 0.04) + right * 0.14;
            self.push_rail(
                wing_l,
                tip,
                0.018,
                6,
                telegraph_color,
                0.25,
                0.2,
                telegraph_emissive,
                material_kind::EMISSIVE_TECH,
            );
            self.push_rail(
                wing_r,
                tip,
                0.018,
                6,
                telegraph_color,
                0.25,
                0.2,
                telegraph_emissive,
                material_kind::EMISSIVE_TECH,
            );
        }
    }

    /// Push a full 3D articulated PBR enemy figure (humanoid or quadruped) with animated limbs,
    /// weapon/shield, glowing visor/eyes, and a 3D glowing ground telegraph ring.
    ///
    /// - `Windup`: pulsing crimson visor, weapon edge, and ground ring.
    /// - `Staggered`: electric cyan parried pose (recoiled torso, flung arms, pulsing cyan ring).
    /// - `Defeated`: collapsed prone pose with cooled armor and dim ring.
    #[allow(clippy::too_many_arguments)]
    pub fn push_articulated_enemy(
        &mut self,
        world_pos: Vec3,
        facing_yaw: f32,
        archetype: EnemyModelArchetype,
        state: EnemyTelegraphState,
        health_ratio: f32,
        time_s: f32,
    ) {
        let yaw = if facing_yaw.is_finite() {
            facing_yaw
        } else {
            0.0
        };
        let t = if time_s.is_finite() { time_s } else { 0.0 };
        let hp = if health_ratio.is_finite() {
            health_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base_rot = Quat::from_rotation_y(yaw);

        let scale = match archetype {
            EnemyModelArchetype::BanditRaider => 1.0,
            EnemyModelArchetype::ShieldSentinel => 1.10,
            EnemyModelArchetype::WildWolf => 1.0,
            EnemyModelArchetype::CoastalStalker => 0.95,
        };

        let (telegraph_color, telegraph_emissive) = match state {
            EnemyTelegraphState::Patrol => ([0.95, 0.56, 0.14], 1.15),
            EnemyTelegraphState::Windup => {
                let pulse = 0.5 + 0.5 * (t * 14.0).sin();
                ([1.0, 0.12, 0.10], 2.8 + 3.0 * pulse)
            }
            EnemyTelegraphState::Staggered => {
                let pulse = 0.5 + 0.5 * (t * 18.0).sin();
                ([0.14, 0.92, 1.0], 2.6 + 2.4 * pulse)
            }
            EnemyTelegraphState::Defeated => ([0.24, 0.26, 0.29], 0.0),
        };

        self.push_ground_telegraph_ring(world_pos, yaw, archetype, state, t);

        if archetype == EnemyModelArchetype::WildWolf {
            self.push_quadruped_wolf(
                world_pos,
                base_rot,
                state,
                hp,
                t,
                telegraph_color,
                telegraph_emissive,
            );
        } else {
            self.push_humanoid_enemy(
                world_pos,
                base_rot,
                archetype,
                state,
                hp,
                t,
                scale,
                telegraph_color,
                telegraph_emissive,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_humanoid_enemy(
        &mut self,
        world_pos: Vec3,
        base_rot: Quat,
        archetype: EnemyModelArchetype,
        state: EnemyTelegraphState,
        hp: f32,
        t: f32,
        scale: f32,
        telegraph_color: [f32; 3],
        telegraph_emissive: f32,
    ) {
        let (armor_primary, armor_accent) = match archetype {
            EnemyModelArchetype::BanditRaider => ([0.22, 0.20, 0.22], [0.68, 0.18, 0.14]),
            EnemyModelArchetype::ShieldSentinel => ([0.26, 0.30, 0.36], [0.76, 0.62, 0.22]),
            EnemyModelArchetype::CoastalStalker => ([0.14, 0.28, 0.32], [0.22, 0.72, 0.68]),
            EnemyModelArchetype::WildWolf => ([0.30, 0.28, 0.26], [0.55, 0.45, 0.35]),
        };

        let body_rot = if state == EnemyTelegraphState::Defeated {
            base_rot * Quat::from_rotation_x(FRAC_PI_2 - 0.10)
        } else {
            base_rot
        };
        let body_origin = if state == EnemyTelegraphState::Defeated {
            world_pos + Vec3::new(0.0, 0.18 * scale, 0.0)
        } else {
            world_pos
        };
        let xf = |local_pos: Vec3, local_rot: Quat| -> (Vec3, Quat) {
            (
                body_origin + body_rot * (local_pos * scale),
                body_rot * local_rot,
            )
        };

        // Articulated pose angles by state.
        let stride = if state == EnemyTelegraphState::Patrol {
            (t * 5.0).sin() * 0.38
        } else {
            0.0
        };
        let (torso_pitch, r_arm_pitch, l_arm_pitch, l_arm_roll) = match state {
            EnemyTelegraphState::Patrol => (0.06, -stride * 0.8 - 0.25, stride * 0.8 - 0.15, 0.10),
            EnemyTelegraphState::Windup => (-0.18, -1.95 - 0.20 * (t * 14.0).sin(), -0.65, 0.28),
            EnemyTelegraphState::Staggered => (-0.32, 0.45, 0.55, -0.58),
            EnemyTelegraphState::Defeated => (0.0, 0.15, -0.20, 0.25),
        };

        // Legs (thigh + shin + boot).
        for (side, leg_swing) in [(-1.0_f32, stride), (1.0_f32, -stride)] {
            let hip_x = 0.13 * side;
            let leg_q = Quat::from_rotation_x(leg_swing);
            let (thigh_p, thigh_q) = xf(
                Vec3::new(hip_x, 0.62, 0.0) + leg_q * Vec3::new(0.0, -0.18, 0.0),
                leg_q,
            );
            self.push_box(
                thigh_p,
                Vec3::new(0.08, 0.20, 0.09) * scale,
                thigh_q,
                armor_primary,
                0.55,
                0.35,
                0.0,
                material_kind::GENERIC_PBR,
            );

            let knee_p = Vec3::new(hip_x, 0.62, 0.0) + leg_q * Vec3::new(0.0, -0.38, 0.0);
            let shin_q = Quat::from_rotation_x(leg_swing * 0.55 - 0.08);
            let (shin_p, shin_world_q) = xf(knee_p + shin_q * Vec3::new(0.0, -0.18, 0.0), shin_q);
            self.push_box(
                shin_p,
                Vec3::new(0.065, 0.19, 0.075) * scale,
                shin_world_q,
                [0.16, 0.17, 0.19],
                0.42,
                0.65,
                0.0,
                material_kind::BRUSHED_STEEL,
            );

            let (boot_p, boot_q) = xf(knee_p + shin_q * Vec3::new(0.0, -0.37, -0.04), shin_world_q);
            self.push_box(
                boot_p,
                Vec3::new(0.07, 0.05, 0.12) * scale,
                boot_q,
                [0.10, 0.10, 0.11],
                0.72,
                0.15,
                0.0,
                material_kind::TIRE_RUBBER,
            );
        }

        // Pelvis & armored torso.
        let torso_q = Quat::from_rotation_x(torso_pitch);
        let (pelvis_p, pelvis_q) = xf(Vec3::new(0.0, 0.84, 0.0), torso_q);
        self.push_box(
            pelvis_p,
            Vec3::new(0.18, 0.09, 0.12) * scale,
            pelvis_q,
            armor_primary,
            0.58,
            0.30,
            0.0,
            material_kind::GENERIC_PBR,
        );

        let chest_w = if archetype == EnemyModelArchetype::ShieldSentinel {
            0.26
        } else {
            0.21
        };
        let (chest_p, chest_q) = xf(
            Vec3::new(0.0, 0.90, 0.0) + torso_q * Vec3::new(0.0, 0.24, 0.0),
            torso_q,
        );
        self.push_box(
            chest_p,
            Vec3::new(chest_w, 0.23, 0.14) * scale,
            chest_q,
            armor_primary,
            0.44,
            0.55,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        // Chest core indicator (reflects health & stagger).
        let (core_p, core_q) = xf(
            Vec3::new(0.0, 0.90, 0.0) + torso_q * Vec3::new(0.0, 0.26, -0.145),
            torso_q,
        );
        let core_emissive = if state == EnemyTelegraphState::Defeated {
            0.0
        } else {
            0.8 + 1.4 * hp
        };
        self.push_box(
            core_p,
            Vec3::new(0.07 * hp.max(0.25), 0.04, 0.015) * scale,
            core_q,
            telegraph_color,
            0.18,
            0.20,
            core_emissive,
            material_kind::EMISSIVE_TECH,
        );

        // Helmeted head + glowing visor.
        let head_base = Vec3::new(0.0, 0.90, 0.0) + torso_q * Vec3::new(0.0, 0.56, 0.0);
        let head_q = torso_q
            * Quat::from_rotation_x(if state == EnemyTelegraphState::Staggered {
                -0.22
            } else {
                0.05
            });
        let (head_p, head_world_q) = xf(head_base, head_q);
        self.push_box(
            head_p,
            Vec3::new(0.12, 0.13, 0.13) * scale,
            head_world_q,
            armor_accent,
            0.36,
            0.65,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        let (visor_p, visor_q) = xf(head_base + head_q * Vec3::new(0.0, 0.02, -0.132), head_q);
        self.push_box(
            visor_p,
            Vec3::new(0.095, 0.032, 0.014) * scale,
            visor_q,
            telegraph_color,
            0.12,
            0.10,
            telegraph_emissive,
            material_kind::EMISSIVE_TECH,
        );

        // Right arm + melee weapon.
        let r_shoulder = Vec3::new(0.0, 0.90, 0.0) + torso_q * Vec3::new(chest_w + 0.07, 0.40, 0.0);
        let r_arm_q = torso_q * Quat::from_rotation_x(r_arm_pitch) * Quat::from_rotation_z(-0.14);
        let (r_pauldron_p, r_pauldron_q) = xf(r_shoulder, r_arm_q);
        self.push_box(
            r_pauldron_p,
            Vec3::new(0.085, 0.075, 0.095) * scale,
            r_pauldron_q,
            armor_accent,
            0.38,
            0.68,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        let (r_arm_p, r_arm_world_q) =
            xf(r_shoulder + r_arm_q * Vec3::new(0.0, -0.24, 0.0), r_arm_q);
        self.push_cylinder(
            r_arm_p,
            0.055 * scale,
            0.22 * scale,
            r_arm_world_q,
            8,
            armor_primary,
            0.52,
            0.45,
            0.0,
            material_kind::GENERIC_PBR,
        );

        let hand_r = r_shoulder + r_arm_q * Vec3::new(0.0, -0.46, -0.05);
        let wep_q = r_arm_q * Quat::from_rotation_x(-FRAC_PI_4);
        let (blade_p, blade_world_q) = xf(hand_r + wep_q * Vec3::new(0.0, 0.0, -0.32), wep_q);
        let wep_len = if archetype == EnemyModelArchetype::CoastalStalker {
            0.24
        } else {
            0.36
        };
        self.push_box(
            blade_p,
            Vec3::new(0.022, 0.045, wep_len) * scale,
            blade_world_q,
            if state == EnemyTelegraphState::Windup {
                telegraph_color
            } else {
                [0.80, 0.84, 0.90]
            },
            0.22,
            0.90,
            if state == EnemyTelegraphState::Windup {
                telegraph_emissive * 0.7
            } else {
                0.0
            },
            if state == EnemyTelegraphState::Windup {
                material_kind::EMISSIVE_TECH
            } else {
                material_kind::BRUSHED_STEEL
            },
        );

        // Left arm + Shield (ShieldSentinel) or offhand dagger (CoastalStalker).
        let l_shoulder =
            Vec3::new(0.0, 0.90, 0.0) + torso_q * Vec3::new(-(chest_w + 0.07), 0.40, 0.0);
        let l_arm_q =
            torso_q * Quat::from_rotation_x(l_arm_pitch) * Quat::from_rotation_z(l_arm_roll);
        let (l_pauldron_p, l_pauldron_q) = xf(l_shoulder, l_arm_q);
        self.push_box(
            l_pauldron_p,
            Vec3::new(0.085, 0.075, 0.095) * scale,
            l_pauldron_q,
            armor_accent,
            0.38,
            0.68,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        let (l_arm_p, l_arm_world_q) =
            xf(l_shoulder + l_arm_q * Vec3::new(0.0, -0.24, 0.0), l_arm_q);
        self.push_cylinder(
            l_arm_p,
            0.055 * scale,
            0.22 * scale,
            l_arm_world_q,
            8,
            armor_primary,
            0.52,
            0.45,
            0.0,
            material_kind::GENERIC_PBR,
        );

        if archetype == EnemyModelArchetype::ShieldSentinel {
            let shield_center = l_shoulder + l_arm_q * Vec3::new(-0.08, -0.32, -0.18);
            let (sh_p, sh_q) = xf(shield_center, l_arm_q);
            self.push_box(
                sh_p,
                Vec3::new(0.28, 0.48, 0.045) * scale,
                sh_q,
                [0.24, 0.28, 0.34],
                0.32,
                0.85,
                0.0,
                material_kind::BRUSHED_STEEL,
            );
            let (sh_trim_p, sh_trim_q) = xf(
                shield_center + l_arm_q * Vec3::new(0.0, 0.0, -0.048),
                l_arm_q,
            );
            self.push_box(
                sh_trim_p,
                Vec3::new(0.05, 0.34, 0.015) * scale,
                sh_trim_q,
                telegraph_color,
                0.15,
                0.20,
                telegraph_emissive * 0.65,
                material_kind::EMISSIVE_TECH,
            );
        } else if archetype == EnemyModelArchetype::CoastalStalker {
            let hand_l = l_shoulder + l_arm_q * Vec3::new(0.0, -0.46, -0.05);
            let off_q = l_arm_q * Quat::from_rotation_x(-FRAC_PI_4);
            let (off_p, off_world_q) = xf(hand_l + off_q * Vec3::new(0.0, 0.0, -0.24), off_q);
            self.push_box(
                off_p,
                Vec3::new(0.020, 0.038, 0.22) * scale,
                off_world_q,
                [0.78, 0.86, 0.90],
                0.20,
                0.92,
                0.0,
                material_kind::BRUSHED_STEEL,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quadruped_wolf(
        &mut self,
        world_pos: Vec3,
        base_rot: Quat,
        state: EnemyTelegraphState,
        hp: f32,
        t: f32,
        telegraph_color: [f32; 3],
        telegraph_emissive: f32,
    ) {
        let fur = [0.28, 0.26, 0.25];
        let mane = [0.18, 0.17, 0.18];
        let body_rot = if state == EnemyTelegraphState::Defeated {
            base_rot * Quat::from_rotation_z(FRAC_PI_2 - 0.12)
        } else {
            base_rot
        };
        let crouch = match state {
            EnemyTelegraphState::Windup => -0.10,
            EnemyTelegraphState::Staggered => -0.06,
            EnemyTelegraphState::Defeated => -0.34,
            EnemyTelegraphState::Patrol => 0.0,
        };
        let xf = |local_pos: Vec3, local_rot: Quat| -> (Vec3, Quat) {
            (
                world_pos + body_rot * (local_pos + Vec3::new(0.0, crouch, 0.0)),
                body_rot * local_rot,
            )
        };

        // Muscular torso + mane ruff.
        let (torso_p, torso_q) = xf(Vec3::new(0.0, 0.56, 0.0), Quat::IDENTITY);
        self.push_box(
            torso_p,
            Vec3::new(0.18, 0.17, 0.44),
            torso_q,
            fur,
            0.82,
            0.05,
            0.0,
            material_kind::GENERIC_PBR,
        );
        let (ruff_p, ruff_q) = xf(Vec3::new(0.0, 0.62, -0.26), Quat::from_rotation_x(0.18));
        self.push_box(
            ruff_p,
            Vec3::new(0.21, 0.19, 0.20),
            ruff_q,
            mane,
            0.86,
            0.04,
            0.0,
            material_kind::GENERIC_PBR,
        );

        // Head, snout, ears, glowing eyes.
        let head_pitch = match state {
            EnemyTelegraphState::Windup => -0.20,
            EnemyTelegraphState::Staggered => 0.28,
            _ => 0.0,
        };
        let head_q = Quat::from_rotation_x(head_pitch);
        let head_base = Vec3::new(0.0, 0.72, -0.52);
        let (head_p, head_world_q) = xf(head_base, head_q);
        self.push_box(
            head_p,
            Vec3::new(0.13, 0.12, 0.15),
            head_world_q,
            fur,
            0.78,
            0.05,
            0.0,
            material_kind::GENERIC_PBR,
        );

        let (snout_p, snout_q) = xf(head_base + head_q * Vec3::new(0.0, -0.03, -0.19), head_q);
        self.push_box(
            snout_p,
            Vec3::new(0.07, 0.06, 0.11),
            snout_q,
            mane,
            0.72,
            0.05,
            0.0,
            material_kind::GENERIC_PBR,
        );

        for side in [-1.0_f32, 1.0_f32] {
            let (ear_p, ear_q) = xf(
                head_base + head_q * Vec3::new(0.08 * side, 0.15, 0.03),
                head_q * Quat::from_rotation_z(-0.18 * side),
            );
            self.push_box(
                ear_p,
                Vec3::new(0.035, 0.065, 0.025),
                ear_q,
                mane,
                0.80,
                0.04,
                0.0,
                material_kind::GENERIC_PBR,
            );

            let (eye_p, eye_q) = xf(
                head_base + head_q * Vec3::new(0.065 * side, 0.035, -0.145),
                head_q,
            );
            self.push_box(
                eye_p,
                Vec3::new(0.022, 0.016, 0.012),
                eye_q,
                telegraph_color,
                0.12,
                0.10,
                telegraph_emissive * hp.max(0.35),
                material_kind::EMISSIVE_TECH,
            );
        }

        // 4 articulated legs.
        let gait = if state == EnemyTelegraphState::Patrol {
            (t * 7.5).sin() * 0.38
        } else {
            0.0
        };
        for (x, z, swing) in [
            (-0.14, -0.30, gait),
            (0.14, -0.30, -gait),
            (-0.14, 0.30, -gait),
            (0.14, 0.30, gait),
        ] {
            let lq = Quat::from_rotation_x(swing);
            let (lp, l_world_q) = xf(Vec3::new(x, 0.42, z) + lq * Vec3::new(0.0, -0.19, 0.0), lq);
            self.push_cylinder(
                lp,
                0.048,
                0.20,
                l_world_q,
                8,
                mane,
                0.78,
                0.05,
                0.0,
                material_kind::GENERIC_PBR,
            );
        }

        // Sweeping tail.
        let tail_wag = if state == EnemyTelegraphState::Defeated {
            0.0
        } else {
            (t * 6.0).sin() * 0.25
        };
        let (tail_start, _) = xf(Vec3::new(0.0, 0.62, 0.42), Quat::IDENTITY);
        let (tail_end, _) = xf(Vec3::new(tail_wag * 0.35, 0.72, 0.78), Quat::IDENTITY);
        self.push_rail(
            tail_start,
            tail_end,
            0.042,
            6,
            mane,
            0.85,
            0.04,
            0.0,
            material_kind::GENERIC_PBR,
        );
    }

    /// Push a streamlined 3D dolphin or reef fish with dorsal fin, pectoral fins, and
    /// travelling S-wave swimming tail articulation for `CoastalBay` & `WaterfallCliff`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_dolphin_or_fish(
        &mut self,
        world_pos: Vec3,
        facing_yaw: f32,
        pitch: f32,
        kind: OceanWildlifeKind,
        scale: f32,
        time_s: f32,
    ) {
        let s = scale.abs().max(0.2);
        let yaw = if facing_yaw.is_finite() {
            facing_yaw
        } else {
            0.0
        };
        let p = if pitch.is_finite() {
            pitch.clamp(-1.2, 1.2)
        } else {
            0.0
        };
        let t = if time_s.is_finite() { time_s } else { 0.0 };
        let base_rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(p);

        let (dorsal_col, belly_col, roughness, swim_freq) = match kind {
            OceanWildlifeKind::Dolphin => ([0.22, 0.38, 0.54], [0.78, 0.84, 0.88], 0.16, 5.5),
            OceanWildlifeKind::ReefFish => ([0.14, 0.66, 0.72], [0.95, 0.68, 0.18], 0.24, 9.0),
        };
        let swim = (t * swim_freq).sin();
        let xf = |local_pos: Vec3, local_rot: Quat| -> (Vec3, Quat) {
            (world_pos + base_rot * (local_pos * s), base_rot * local_rot)
        };

        // Main streamlined torso (aligned along -Z forward).
        let (body_p, body_q) = xf(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
        self.push_cylinder(
            body_p,
            0.22 * s,
            0.55 * s,
            body_q,
            12,
            dorsal_col,
            roughness,
            0.12,
            0.0,
            material_kind::CAR_PAINT,
        );

        // Pale/accent belly keel.
        let (belly_p, belly_q) = xf(Vec3::new(0.0, -0.10, 0.04), Quat::IDENTITY);
        self.push_box(
            belly_p,
            Vec3::new(0.14, 0.10, 0.44) * s,
            belly_q,
            belly_col,
            roughness,
            0.08,
            0.0,
            material_kind::GENERIC_PBR,
        );

        // Tapered snout / rostrum.
        let (snout_p, snout_q) = xf(
            Vec3::new(0.0, -0.02, -0.72),
            Quat::from_rotation_x(FRAC_PI_2),
        );
        self.push_cylinder(
            snout_p,
            0.11 * s,
            0.24 * s,
            snout_q,
            10,
            dorsal_col,
            roughness,
            0.12,
            0.0,
            material_kind::CAR_PAINT,
        );

        // Swept-back dorsal fin.
        let (dorsal_p, dorsal_q) = xf(Vec3::new(0.0, 0.28, 0.06), Quat::from_rotation_x(-0.42));
        self.push_ramp(
            dorsal_p,
            Vec3::new(0.025, 0.18, 0.16) * s,
            dorsal_q,
            dorsal_col,
            roughness,
            0.10,
            0.0,
            material_kind::CAR_PAINT,
        );

        // Left & right pectoral fins.
        for side in [-1.0_f32, 1.0_f32] {
            let pec_q = Quat::from_rotation_y(0.45 * side) * Quat::from_rotation_z(0.28 * side);
            let (pec_p, pec_world_q) = xf(Vec3::new(0.26 * side, -0.06, -0.12), pec_q);
            self.push_box(
                pec_p,
                Vec3::new(0.18, 0.018, 0.09) * s,
                pec_world_q,
                dorsal_col,
                roughness,
                0.10,
                0.0,
                material_kind::GENERIC_PBR,
            );
        }

        // Articulated swimming tail peduncle + fin (vertical heave for Dolphin, lateral S-wave for ReefFish).
        let tail_q = match kind {
            OceanWildlifeKind::Dolphin => Quat::from_rotation_x(swim * 0.34),
            OceanWildlifeKind::ReefFish => Quat::from_rotation_y(swim * 0.42),
        };
        let tail_root = Vec3::new(0.0, 0.0, 0.52);
        let (ped_p, ped_q) = xf(
            tail_root + tail_q * Vec3::new(0.0, 0.0, 0.24),
            tail_q * Quat::from_rotation_x(FRAC_PI_2),
        );
        self.push_cylinder(
            ped_p,
            0.10 * s,
            0.26 * s,
            ped_q,
            8,
            dorsal_col,
            roughness,
            0.12,
            0.0,
            material_kind::CAR_PAINT,
        );

        let fluke_pos = tail_root + tail_q * Vec3::new(0.0, 0.0, 0.52);
        let fluke_half = match kind {
            OceanWildlifeKind::Dolphin => Vec3::new(0.32, 0.022, 0.12) * s,
            OceanWildlifeKind::ReefFish => Vec3::new(0.022, 0.26, 0.14) * s,
        };
        let (fluke_p, fluke_q) = xf(fluke_pos, tail_q);
        self.push_box(
            fluke_p,
            fluke_half,
            fluke_q,
            dorsal_col,
            roughness,
            0.12,
            0.0,
            material_kind::CAR_PAINT,
        );
    }

    /// Push a flapping-wing 3D coastal seagull for `CoastalBay` & `WaterfallCliff`.
    pub fn push_seagull(
        &mut self,
        world_pos: Vec3,
        facing_yaw: f32,
        bank_roll: f32,
        scale: f32,
        flap_phase: f32,
    ) {
        let s = scale.abs().max(0.25);
        let yaw = if facing_yaw.is_finite() {
            facing_yaw
        } else {
            0.0
        };
        let roll = if bank_roll.is_finite() {
            bank_roll.clamp(-1.1, 1.1)
        } else {
            0.0
        };
        let phase = if flap_phase.is_finite() {
            flap_phase
        } else {
            0.0
        };
        let base_rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(roll);

        let white = [0.94, 0.95, 0.97];
        let slate = [0.36, 0.42, 0.48];
        let beak = [0.95, 0.68, 0.12];
        let xf = |local_pos: Vec3, local_rot: Quat| -> (Vec3, Quat) {
            (world_pos + base_rot * (local_pos * s), base_rot * local_rot)
        };

        // Gull body, head, beak, and fanned tail.
        let (body_p, body_q) = xf(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
        self.push_cylinder(
            body_p,
            0.075 * s,
            0.22 * s,
            body_q,
            8,
            white,
            0.72,
            0.02,
            0.0,
            material_kind::GENERIC_PBR,
        );

        let (head_p, head_q) = xf(Vec3::new(0.0, 0.04, -0.25), Quat::IDENTITY);
        self.push_box(
            head_p,
            Vec3::new(0.055, 0.055, 0.075) * s,
            head_q,
            white,
            0.70,
            0.02,
            0.0,
            material_kind::GENERIC_PBR,
        );

        let (beak_p, beak_q) = xf(Vec3::new(0.0, 0.03, -0.36), Quat::IDENTITY);
        self.push_box(
            beak_p,
            Vec3::new(0.016, 0.014, 0.055) * s,
            beak_q,
            beak,
            0.45,
            0.05,
            0.0,
            material_kind::GENERIC_PBR,
        );

        let (tail_p, tail_q) = xf(Vec3::new(0.0, 0.01, 0.27), Quat::IDENTITY);
        self.push_box(
            tail_p,
            Vec3::new(0.11, 0.012, 0.09) * s,
            tail_q,
            slate,
            0.76,
            0.02,
            0.0,
            material_kind::GENERIC_PBR,
        );

        // Two-jointed flapping wings.
        let inner_flap = phase.sin() * 0.46;
        let outer_flap = (phase - 0.55).sin() * 0.36;
        for side in [-1.0_f32, 1.0_f32] {
            let inner_q = Quat::from_rotation_z(inner_flap * side);
            let inner_root = Vec3::new(0.06 * side, 0.03, -0.04);
            let (in_p, in_world_q) = xf(
                inner_root + inner_q * Vec3::new(0.24 * side, 0.0, 0.0),
                inner_q,
            );
            self.push_box(
                in_p,
                Vec3::new(0.24, 0.014, 0.11) * s,
                in_world_q,
                white,
                0.74,
                0.02,
                0.0,
                material_kind::GENERIC_PBR,
            );

            let elbow = inner_root + inner_q * Vec3::new(0.46 * side, 0.0, 0.02);
            let outer_q = inner_q
                * Quat::from_rotation_z(outer_flap * side)
                * Quat::from_rotation_y(-0.22 * side);
            let (out_p, out_world_q) =
                xf(elbow + outer_q * Vec3::new(0.22 * side, 0.0, 0.0), outer_q);
            self.push_box(
                out_p,
                Vec3::new(0.22, 0.011, 0.085) * s,
                out_world_q,
                slate,
                0.76,
                0.02,
                0.0,
                material_kind::GENERIC_PBR,
            );
        }
    }

    /// Push a detailed 1:1 3D PBR first-person Voyager weapon viewmodel in world space
    /// for all 5 archetypes and all 5 optics, with ADS centering, recoil kickback, and sway.
    #[allow(clippy::too_many_arguments)]
    pub fn push_voyager_1p_viewmodel(
        &mut self,
        camera_eye: Vec3,
        camera_rot: Quat,
        weapon: VoyagerWeaponModelKind,
        optic: VoyagerOpticModelKind,
        ads_blend: f32,
        recoil: f32,
        time_s: f32,
    ) {
        let ads = if ads_blend.is_finite() {
            ads_blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rec = if recoil.is_finite() {
            recoil.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let t = if time_s.is_finite() { time_s } else { 0.0 };
        let cam_q = camera_rot.normalize();

        let sway_scale = 1.0 - 0.72 * ads;
        let sway_x = (t * 1.7).sin() * 0.0045 * sway_scale;
        let sway_y = (t * 3.4).cos() * 0.0035 * sway_scale;

        let hip_offset = match weapon {
            VoyagerWeaponModelKind::Sidearm => Vec3::new(0.20, -0.20, -0.40),
            _ => Vec3::new(0.24, -0.22, -0.46),
        };
        let ads_offset = Vec3::new(0.0, -0.115, -0.34);
        let local_origin =
            hip_offset.lerp(ads_offset, ads) + Vec3::new(sway_x, sway_y, rec * 0.055);

        let weapon_origin = camera_eye + cam_q * local_origin;
        let weapon_rot = cam_q * Quat::from_rotation_x(rec * 0.14);

        let cooked_id = match weapon {
            VoyagerWeaponModelKind::Carbine => CookedMeshId::WeaponUrgiCarbine,
            VoyagerWeaponModelKind::MarksmanDmr => CookedMeshId::WeaponSniperRifle,
            VoyagerWeaponModelKind::TacticalShotgun => CookedMeshId::WeaponBenelliShotgun,
            VoyagerWeaponModelKind::SubmachineGun => CookedMeshId::WeaponMp7Smg,
            VoyagerWeaponModelKind::Sidearm => CookedMeshId::WeaponPaintballCarbine,
        };
        if self.has_cooked_mesh(cooked_id) {
            let cooked_hip = match weapon {
                VoyagerWeaponModelKind::Sidearm => Vec3::new(0.20, -0.20, -0.44),
                _ => Vec3::new(0.23, -0.21, -0.52),
            };
            let cooked_ads = Vec3::new(0.0, -0.135, -0.44);
            let cooked_local =
                cooked_hip.lerp(cooked_ads, ads) + Vec3::new(sway_x, sway_y, rec * 0.055);
            let cooked_origin = camera_eye + cam_q * cooked_local;
            let model = Mat4::from_rotation_translation(weapon_rot, cooked_origin);
            self.push_cooked_instance(cooked_id, model, None, None);
            return;
        }

        let xf = |local_pos: Vec3, local_rot: Quat| -> (Vec3, Quat) {
            (
                weapon_origin + weapon_rot * local_pos,
                weapon_rot * local_rot,
            )
        };

        let spec = VoyagerWeaponGeometrySpec::for_kind(weapon);

        // 1. Receiver body + top Picatinny rail.
        let (rec_p, rec_q) = xf(Vec3::ZERO, Quat::IDENTITY);
        self.push_box(
            rec_p,
            spec.receiver_half,
            rec_q,
            spec.receiver_color,
            0.34,
            0.72,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        let (rail_p, rail_q) = xf(
            Vec3::new(0.0, spec.receiver_half.y + 0.008, -0.02),
            Quat::IDENTITY,
        );
        self.push_box(
            rail_p,
            Vec3::new(0.012, 0.008, spec.receiver_half.z * 0.92),
            rail_q,
            [0.14, 0.15, 0.17],
            0.28,
            0.88,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        // 2. Handguard / forend (absent on compact Sidearm).
        if spec.handguard_len > 0.0 {
            let hg_z = -(spec.receiver_half.z + spec.handguard_len * 0.5);
            let (hg_p, hg_q) = xf(Vec3::new(0.0, 0.004, hg_z), Quat::IDENTITY);
            self.push_box(
                hg_p,
                Vec3::new(
                    spec.receiver_half.x * 0.92,
                    spec.receiver_half.y * 0.82,
                    spec.handguard_len * 0.5,
                ),
                hg_q,
                spec.accent_color,
                0.44,
                0.45,
                0.0,
                material_kind::GENERIC_PBR,
            );
        }

        // 3. Fluted barrel + suppressor/muzzle brake (aligned along -Z).
        let barrel_z = -(spec.receiver_half.z + spec.handguard_len + spec.barrel_len * 0.5);
        let (brl_p, brl_q) = xf(
            Vec3::new(0.0, 0.012, barrel_z),
            Quat::from_rotation_x(FRAC_PI_2),
        );
        self.push_cylinder(
            brl_p,
            spec.barrel_radius,
            spec.barrel_len * 0.5,
            brl_q,
            10,
            [0.18, 0.20, 0.23],
            0.24,
            0.92,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        let muzzle_z =
            -(spec.receiver_half.z + spec.handguard_len + spec.barrel_len + spec.muzzle_len * 0.5);
        let (muz_p, muz_q) = xf(
            Vec3::new(0.0, 0.012, muzzle_z),
            Quat::from_rotation_x(FRAC_PI_2),
        );
        self.push_cylinder(
            muz_p,
            spec.muzzle_radius,
            spec.muzzle_len * 0.5,
            muz_q,
            10,
            [0.11, 0.12, 0.14],
            0.30,
            0.85,
            0.0,
            material_kind::BRUSHED_STEEL,
        );

        // Shotgun underbarrel tube magazine.
        if weapon == VoyagerWeaponModelKind::TacticalShotgun {
            let tube_z = -(spec.receiver_half.z + spec.handguard_len * 0.72);
            let (tube_p, tube_q) = xf(
                Vec3::new(0.0, -0.022, tube_z),
                Quat::from_rotation_x(FRAC_PI_2),
            );
            self.push_cylinder(
                tube_p,
                0.013,
                (spec.handguard_len + spec.barrel_len * 0.65) * 0.5,
                tube_q,
                8,
                [0.22, 0.24, 0.26],
                0.26,
                0.90,
                0.0,
                material_kind::BRUSHED_STEEL,
            );
        }

        // 4. Pistol grip, magazine, and stock.
        let grip_q = Quat::from_rotation_x(0.32);
        let (grip_p, grip_world_q) = xf(
            Vec3::new(
                0.0,
                -spec.receiver_half.y - 0.045,
                spec.receiver_half.z * 0.45,
            ),
            grip_q,
        );
        self.push_box(
            grip_p,
            Vec3::new(0.015, 0.048, 0.022),
            grip_world_q,
            [0.12, 0.12, 0.13],
            0.78,
            0.05,
            0.0,
            material_kind::TIRE_RUBBER,
        );

        if spec.mag_len > 0.0 {
            let mag_q = Quat::from_rotation_x(-0.18);
            let (mag_p, mag_world_q) = xf(
                Vec3::new(0.0, -spec.receiver_half.y - spec.mag_len * 0.45, -0.025),
                mag_q,
            );
            self.push_box(
                mag_p,
                Vec3::new(0.013, spec.mag_len * 0.5, 0.028),
                mag_world_q,
                [0.15, 0.16, 0.18],
                0.42,
                0.65,
                0.0,
                material_kind::BRUSHED_STEEL,
            );
        }

        if spec.has_stock {
            let (stk_p, stk_q) = xf(
                Vec3::new(0.0, -0.008, spec.receiver_half.z + 0.095),
                Quat::IDENTITY,
            );
            self.push_box(
                stk_p,
                Vec3::new(0.017, 0.042, 0.095),
                stk_q,
                spec.accent_color,
                0.52,
                0.25,
                0.0,
                material_kind::GENERIC_PBR,
            );
        }

        // 5. Mounted Voyager optic on top rail.
        self.push_voyager_optic(&xf, spec.receiver_half.y + 0.016, optic);
    }

    fn push_voyager_optic(
        &mut self,
        xf: &dyn Fn(Vec3, Quat) -> (Vec3, Quat),
        rail_top_y: f32,
        optic: VoyagerOpticModelKind,
    ) {
        let dark_metal = [0.13, 0.14, 0.16];
        match optic {
            VoyagerOpticModelKind::IronSights => {
                let (rear_p, rear_q) = xf(Vec3::new(0.0, rail_top_y + 0.014, 0.05), Quat::IDENTITY);
                self.push_box(
                    rear_p,
                    Vec3::new(0.014, 0.014, 0.010),
                    rear_q,
                    dark_metal,
                    0.28,
                    0.90,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (front_p, front_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.015, -0.14), Quat::IDENTITY);
                self.push_box(
                    front_p,
                    Vec3::new(0.004, 0.015, 0.005),
                    front_q,
                    [0.95, 0.35, 0.12],
                    0.20,
                    0.20,
                    1.2,
                    material_kind::EMISSIVE_TECH,
                );
            }
            VoyagerOpticModelKind::RedDot => {
                let (mount_p, mount_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.008, -0.01), Quat::IDENTITY);
                self.push_box(
                    mount_p,
                    Vec3::new(0.015, 0.008, 0.026),
                    mount_q,
                    dark_metal,
                    0.30,
                    0.88,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (tube_p, tube_q) = xf(
                    Vec3::new(0.0, rail_top_y + 0.026, -0.01),
                    Quat::from_rotation_x(FRAC_PI_2),
                );
                self.push_cylinder(
                    tube_p,
                    0.016,
                    0.030,
                    tube_q,
                    12,
                    dark_metal,
                    0.28,
                    0.88,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (lens_p, lens_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.026, -0.041), Quat::IDENTITY);
                self.push_box(
                    lens_p,
                    Vec3::new(0.011, 0.011, 0.002),
                    lens_q,
                    [1.0, 0.18, 0.14],
                    0.08,
                    0.10,
                    2.2,
                    material_kind::EMISSIVE_TECH,
                );
            }
            VoyagerOpticModelKind::Holographic => {
                let (base_p, base_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.009, -0.01), Quat::IDENTITY);
                self.push_box(
                    base_p,
                    Vec3::new(0.020, 0.009, 0.038),
                    base_q,
                    dark_metal,
                    0.34,
                    0.82,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (hood_p, hood_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.032, -0.012), Quat::IDENTITY);
                self.push_box(
                    hood_p,
                    Vec3::new(0.021, 0.016, 0.032),
                    hood_q,
                    [0.18, 0.19, 0.21],
                    0.38,
                    0.78,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (holo_p, holo_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.028, -0.045), Quat::IDENTITY);
                self.push_box(
                    holo_p,
                    Vec3::new(0.014, 0.011, 0.002),
                    holo_q,
                    [0.18, 0.96, 0.82],
                    0.08,
                    0.10,
                    2.4,
                    material_kind::EMISSIVE_TECH,
                );
            }
            VoyagerOpticModelKind::Acog4x => {
                let (body_p, body_q) = xf(
                    Vec3::new(0.0, rail_top_y + 0.024, -0.01),
                    Quat::from_rotation_x(FRAC_PI_2),
                );
                self.push_cylinder(
                    body_p,
                    0.018,
                    0.055,
                    body_q,
                    12,
                    dark_metal,
                    0.28,
                    0.88,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (fiber_p, fiber_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.045, -0.01), Quat::IDENTITY);
                self.push_box(
                    fiber_p,
                    Vec3::new(0.004, 0.004, 0.038),
                    fiber_q,
                    [1.0, 0.26, 0.10],
                    0.10,
                    0.10,
                    2.8,
                    material_kind::EMISSIVE_TECH,
                );
            }
            VoyagerOpticModelKind::Sniper8x => {
                let (tube_p, tube_q) = xf(
                    Vec3::new(0.0, rail_top_y + 0.026, -0.02),
                    Quat::from_rotation_x(FRAC_PI_2),
                );
                self.push_cylinder(
                    tube_p,
                    0.016,
                    0.095,
                    tube_q,
                    12,
                    dark_metal,
                    0.24,
                    0.92,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (bell_p, bell_q) = xf(
                    Vec3::new(0.0, rail_top_y + 0.026, -0.105),
                    Quat::from_rotation_x(FRAC_PI_2),
                );
                self.push_cylinder(
                    bell_p,
                    0.024,
                    0.032,
                    bell_q,
                    12,
                    dark_metal,
                    0.24,
                    0.92,
                    0.0,
                    material_kind::BRUSHED_STEEL,
                );
                let (lens_p, lens_q) =
                    xf(Vec3::new(0.0, rail_top_y + 0.026, -0.138), Quat::IDENTITY);
                self.push_box(
                    lens_p,
                    Vec3::new(0.016, 0.016, 0.002),
                    lens_q,
                    [0.16, 0.84, 0.62],
                    0.06,
                    0.15,
                    1.4,
                    material_kind::EMISSIVE_TECH,
                );
            }
        }
    }

    /// Push a translucent animated waterfall curtain quad (`p00 -> p10 -> p11 -> p01`) into the
    /// `waterfall_pipe` staging buffer.
    ///
    /// Convention: `uv.x` spans `[0, 1]` across curtain width, `uv.y` spans `[0, 1]` from cliff
    /// spillway lip (`0.0`) down to plunge pool impact (`1.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_waterfall_quad(
        &mut self,
        p00: Vec3,
        p10: Vec3,
        p11: Vec3,
        p01: Vec3,
        n00: Vec3,
        n10: Vec3,
        n11: Vec3,
        n01: Vec3,
        uv00: [f32; 2],
        uv10: [f32; 2],
        uv11: [f32; 2],
        uv01: [f32; 2],
        foam_weight: f32,
        alpha: f32,
    ) {
        let foam = foam_weight.clamp(0.0, 1.0);
        let a = alpha.clamp(0.0, 1.0);
        let tint = [0.82, 0.94, 0.98];
        let v00 = PropVertex::new(
            p00,
            n00,
            uv00,
            tint,
            0.12,
            foam,
            1.0,
            material_kind::WATERFALL,
            a,
        );
        let v10 = PropVertex::new(
            p10,
            n10,
            uv10,
            tint,
            0.12,
            foam,
            1.0,
            material_kind::WATERFALL,
            a,
        );
        let v11 = PropVertex::new(
            p11,
            n11,
            uv11,
            tint,
            0.12,
            foam,
            1.0,
            material_kind::WATERFALL,
            a,
        );
        let v01 = PropVertex::new(
            p01,
            n01,
            uv01,
            tint,
            0.12,
            foam,
            1.0,
            material_kind::WATERFALL,
            a,
        );

        self.waterfall_verts.push(v00);
        self.waterfall_verts.push(v10);
        self.waterfall_verts.push(v11);

        self.waterfall_verts.push(v00);
        self.waterfall_verts.push(v11);
        self.waterfall_verts.push(v01);
    }

    /// Push an indexed waterfall ribbon mesh (such as `WaterfallCascadeMesh` from `fernbank_waterfall.rs`).
    pub fn push_waterfall_indexed(
        &mut self,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        foam_weights: &[f32],
        indices: &[u32],
        alpha: f32,
    ) {
        let len = positions
            .len()
            .min(normals.len())
            .min(uvs.len())
            .min(foam_weights.len());
        if len == 0 || indices.len() < 3 {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let tint = [0.82, 0.94, 0.98];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= len || i1 >= len || i2 >= len {
                continue;
            }
            for idx in [i0, i1, i2] {
                self.waterfall_verts.push(PropVertex::new(
                    Vec3::from_array(positions[idx]),
                    Vec3::from_array(normals[idx]),
                    uvs[idx],
                    tint,
                    0.12,
                    foam_weights[idx].clamp(0.0, 1.0),
                    1.0,
                    material_kind::WATERFALL,
                    a,
                ));
            }
        }
    }

    /// Push a sleek, glowing translucent vertical zone sky beacon spire & hovering diamond ring
    /// at `[world_xz[0], base_y, world_xz[1]]` rendered through the alpha-blended `waterfall_pipe`.
    pub fn push_zone_beacon(
        &mut self,
        world_xz: [f32; 2],
        base_y: f32,
        color: [f32; 3],
        time_s: f32,
    ) {
        if !world_xz[0].is_finite() || !world_xz[1].is_finite() || !base_y.is_finite() {
            return;
        }
        let t = if time_s.is_finite() { time_s } else { 0.0 };
        let col = [
            if color[0].is_finite() {
                color[0].clamp(0.0, 4.0)
            } else {
                0.25
            },
            if color[1].is_finite() {
                color[1].clamp(0.0, 4.0)
            } else {
                0.85
            },
            if color[2].is_finite() {
                color[2].clamp(0.0, 4.0)
            } else {
                1.0
            },
        ];
        let origin = Vec3::new(world_xz[0], base_y, world_xz[1]);

        let push_tapered_ring = |verts: &mut Vec<PropVertex>,
                                 segs: u32,
                                 y0: f32,
                                 y1: f32,
                                 r0: f32,
                                 r1: f32,
                                 v0: f32,
                                 v1: f32,
                                 yaw_off: f32,
                                 beam_mode: f32,
                                 emissive: f32,
                                 alpha: f32| {
            let dy = (y1 - y0).max(1e-3);
            let dr = r0 - r1;
            for i in 0..segs {
                let u0 = i as f32 / segs as f32;
                let u1 = (i + 1) as f32 / segs as f32;
                let a0 = u0 * TAU + yaw_off;
                let a1 = u1 * TAU + yaw_off;
                let rad0 = Vec3::new(a0.cos(), 0.0, -a0.sin());
                let rad1 = Vec3::new(a1.cos(), 0.0, -a1.sin());
                let n0 = (rad0 * dy + Vec3::Y * dr).try_normalize().unwrap_or(rad0);
                let n1 = (rad1 * dy + Vec3::Y * dr).try_normalize().unwrap_or(rad1);

                let p00 = origin + Vec3::new(rad0.x * r0, y0, rad0.z * r0);
                let p10 = origin + Vec3::new(rad1.x * r0, y0, rad1.z * r0);
                let p11 = origin + Vec3::new(rad1.x * r1, y1, rad1.z * r1);
                let p01 = origin + Vec3::new(rad0.x * r1, y1, rad0.z * r1);

                let mk = |pos: Vec3, n: Vec3, uv: [f32; 2]| {
                    PropVertex::new(
                        pos,
                        n,
                        uv,
                        col,
                        0.10,
                        beam_mode,
                        emissive,
                        material_kind::EMISSIVE_TECH,
                        alpha,
                    )
                };
                let q00 = mk(p00, n0, [u0, v0]);
                let q10 = mk(p10, n1, [u1, v0]);
                let q11 = mk(p11, n1, [u1, v1]);
                let q01 = mk(p01, n0, [u0, v1]);
                verts.push(q00);
                verts.push(q10);
                verts.push(q11);
                verts.push(q00);
                verts.push(q11);
                verts.push(q01);
            }
        };

        // 1. Sleek outer volumetric light column (3 tapered vertical tiers rising 48 m into the sky).
        let outer_tiers = [
            (0.0_f32, 5.5_f32, 0.92_f32, 0.44_f32, 0.0_f32, 0.12_f32),
            (5.5, 21.0, 0.44, 0.28, 0.12, 0.45),
            (21.0, 48.0, 0.28, 0.14, 0.45, 1.0),
        ];
        for (y0, y1, r0, r1, v0, v1) in outer_tiers {
            push_tapered_ring(
                &mut self.waterfall_verts,
                12,
                y0,
                y1,
                r0,
                r1,
                v0,
                v1,
                0.0,
                0.0,
                2.4,
                0.60,
            );
        }

        // 2. Intense bright inner core laser spire (44 m).
        push_tapered_ring(
            &mut self.waterfall_verts,
            8,
            0.0,
            44.0,
            0.20,
            0.05,
            0.0,
            1.0,
            FRAC_PI_4 * 0.5,
            0.45,
            3.8,
            0.84,
        );

        // 3. Hovering, rotating translucent beacon halo ring near base_y + 2.4 m.
        let halo_y = 2.4 + 0.32 * (t * 2.2).sin();
        push_tapered_ring(
            &mut self.waterfall_verts,
            8,
            halo_y - 0.18,
            halo_y + 0.18,
            1.12,
            0.96,
            0.08,
            0.14,
            t * 1.25,
            1.0,
            2.9,
            0.78,
        );
    }

    /// Grow GPU vertex buffers (power-of-two growth) if the current frame exceeds capacity.
    /// Zero allocations once the scene's peak vertex count has been warmed up.
    pub fn ensure_gpu_capacity(&mut self, device: &Device) {
        if self.static_opaque_verts.len() > self.static_opaque_vb_cap {
            let new_cap = self
                .static_opaque_verts
                .len()
                .next_power_of_two()
                .max(INITIAL_OPAQUE_VERTEX_CAPACITY);
            self.static_opaque_vb =
                create_vertex_buffer(device, "Fernbank world props static opaque VB", new_cap);
            self.static_opaque_vb_cap = new_cap;
            self.static_opaque_dirty = true;
        }
        if self.opaque_verts.len() > self.opaque_vb_cap {
            let new_cap = self
                .opaque_verts
                .len()
                .next_power_of_two()
                .max(INITIAL_OPAQUE_VERTEX_CAPACITY);
            self.opaque_vb =
                create_vertex_buffer(device, "Fernbank world props opaque VB", new_cap);
            self.opaque_vb_cap = new_cap;
        }
        if self.waterfall_verts.len() > self.waterfall_vb_cap {
            let new_cap = self
                .waterfall_verts
                .len()
                .next_power_of_two()
                .max(INITIAL_WATERFALL_VERTEX_CAPACITY);
            self.waterfall_vb =
                create_vertex_buffer(device, "Fernbank world props waterfall VB", new_cap);
            self.waterfall_vb_cap = new_cap;
        }
        if self.cooked_instances.len() > self.cooked_inst_cap {
            let new_cap = self
                .cooked_instances
                .len()
                .next_power_of_two()
                .max(INITIAL_COOKED_INST_CAPACITY);
            let (buf, bg) = create_cooked_inst_buffer(
                device,
                &self.cooked_inst_bgl,
                new_cap,
                self.cooked_inst_stride,
            );
            self.cooked_inst_buf = buf;
            self.cooked_inst_bg = bg;
            self.cooked_inst_cap = new_cap;
        }
    }

    /// Upload uniforms + staged dynamic vertex buffers (auto-growing GPU buffers if needed) and
    /// issue `opaque_pipe`, `cooked_pipe`, and `waterfall_pipe` draw calls into `render_pass`.
    ///
    /// Safe no-op when all vertex lists and cooked instances are empty (zero panics on empty buffers).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_and_draw(
        &mut self,
        device: &Device,
        queue: &Queue,
        render_pass: &mut RenderPass<'_>,
        view_proj: Mat4,
        camera_eye: Vec3,
        sun_dir: Vec3,
        time_s: f32,
        flood_surge: f32,
    ) {
        if !self.pending_tex_uploads.is_empty() {
            for up in self.pending_tex_uploads.drain(..) {
                let mut w = up.mips.width.max(1);
                let mut h = up.mips.height.max(1);
                for (mip_idx, data) in up.mips.mip_levels.iter().enumerate() {
                    queue.write_texture(
                        TexelCopyTextureInfo {
                            texture: &up.texture,
                            mip_level: mip_idx as u32,
                            origin: Origin3d::ZERO,
                            aspect: TextureAspect::All,
                        },
                        data,
                        TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(4 * w),
                            rows_per_image: Some(h),
                        },
                        Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    w = (w / 2).max(1);
                    h = (h / 2).max(1);
                }
            }
        }

        if self.static_opaque_verts.is_empty()
            && self.opaque_verts.is_empty()
            && self.waterfall_verts.is_empty()
            && self.cooked_instances.is_empty()
        {
            return;
        }

        self.ensure_gpu_capacity(device);

        let unit_sun = sun_dir
            .try_normalize()
            .unwrap_or(Vec3::new(0.45, 0.80, 0.39).normalize());
        let (sun_rgb, sky_rgb, fog_rgb) = atmosphere_for_sun(unit_sun);
        let surge = if flood_surge.is_finite() {
            flood_surge.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let uniform = WorldPropsUniform {
            view_proj: view_proj.to_cols_array_2d(),
            eye_time: [camera_eye.x, camera_eye.y, camera_eye.z, time_s],
            sun_surge: [unit_sun.x, unit_sun.y, unit_sun.z, surge],
            sun_fog: [sun_rgb[0], sun_rgb[1], sun_rgb[2], self.fog_density],
            sky_meta: [
                sky_rgb[0],
                sky_rgb[1],
                sky_rgb[2],
                if target_expects_linear(self.color_format) {
                    1.0
                } else {
                    0.0
                },
            ],
            fog_ground: [fog_rgb[0], fog_rgb[1], fog_rgb[2], self.ground_y],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        let mut opaque_bound = false;
        if !self.static_opaque_verts.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.static_opaque_verts);
            if self.static_opaque_dirty {
                queue.write_buffer(&self.static_opaque_vb, 0, bytes);
                self.static_opaque_dirty = false;
            }
            render_pass.set_pipeline(&self.opaque_pipe);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            opaque_bound = true;
            render_pass.set_vertex_buffer(0, self.static_opaque_vb.slice(..bytes.len() as u64));
            render_pass.draw(0..self.static_opaque_verts.len() as u32, 0..1);
        }

        if !self.opaque_verts.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.opaque_verts);
            queue.write_buffer(&self.opaque_vb, 0, bytes);
            if !opaque_bound {
                render_pass.set_pipeline(&self.opaque_pipe);
                render_pass.set_bind_group(0, &self.bind_group, &[]);
            }
            render_pass.set_vertex_buffer(0, self.opaque_vb.slice(..bytes.len() as u64));
            render_pass.draw(0..self.opaque_verts.len() as u32, 0..1);
        }

        if !self.cooked_instances.is_empty()
            && let Some(lib) = &self.cooked_library
        {
            let total_bytes = self.cooked_instances.len() * self.cooked_inst_stride;
            self.cooked_inst_staging.resize(total_bytes, 0);
            for (i, inst) in self.cooked_instances.iter().enumerate() {
                let offset = i * self.cooked_inst_stride;
                let src = bytemuck::bytes_of(&inst.uniform);
                self.cooked_inst_staging[offset..offset + src.len()].copy_from_slice(src);
            }
            queue.write_buffer(&self.cooked_inst_buf, 0, &self.cooked_inst_staging);
            render_pass.set_pipeline(&self.cooked_pipe);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            for (i, inst) in self.cooked_instances.iter().enumerate() {
                let Some(gpu_mesh) = lib.meshes.get(&inst.id) else {
                    continue;
                };
                let dyn_offset = (i * self.cooked_inst_stride) as u32;
                render_pass.set_bind_group(1, &self.cooked_inst_bg, &[dyn_offset]);
                render_pass.set_vertex_buffer(0, gpu_mesh.vb.slice(..));
                render_pass.set_index_buffer(gpu_mesh.ib.slice(..), IndexFormat::Uint32);
                for sub in &gpu_mesh.submeshes {
                    render_pass.set_bind_group(2, sub.tex_bg.as_ref(), &[]);
                    render_pass.draw_indexed(
                        sub.index_start..sub.index_start + sub.index_count,
                        0,
                        0..1,
                    );
                }
            }
        }

        if !self.waterfall_verts.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.waterfall_verts);
            queue.write_buffer(&self.waterfall_vb, 0, bytes);
            render_pass.set_pipeline(&self.waterfall_pipe);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.waterfall_vb.slice(..bytes.len() as u64));
            render_pass.draw(0..self.waterfall_verts.len() as u32, 0..1);
        }
    }
}

fn create_cooked_gpu_texture(
    device: &Device,
    layout: &BindGroupLayout,
    sampler: &Sampler,
    label: &str,
    width: u32,
    height: u32,
    mip_level_count: u32,
) -> (Texture, BindGroup) {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_level_count.max(1),
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor::default());
    let bg = device.create_bind_group(&BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&view),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(sampler),
            },
        ],
    });
    (texture, bg)
}

fn create_vertex_buffer(device: &Device, label: &str, vertex_capacity: usize) -> Buffer {
    let cap = vertex_capacity.max(1);
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: (cap * std::mem::size_of::<PropVertex>()) as u64,
        usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_cooked_inst_buffer(
    device: &Device,
    layout: &BindGroupLayout,
    capacity: usize,
    stride: usize,
) -> (Buffer, BindGroup) {
    let cap = capacity.max(1);
    let buf = device.create_buffer(&BufferDescriptor {
        label: Some("Fernbank cooked instance uniform buffer"),
        size: (cap * stride) as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&BindGroupDescriptor {
        label: Some("Fernbank cooked instance bind group"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::Buffer(BufferBinding {
                buffer: &buf,
                offset: 0,
                size: NonZeroU64::new(std::mem::size_of::<CookedInstanceUniform>() as u64),
            }),
        }],
    });
    (buf, bg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::proj;

    #[test]
    fn prop_vertex_and_uniform_layouts_are_gpu_aligned() {
        assert_eq!(std::mem::size_of::<PropVertex>(), 64);
        assert_eq!(std::mem::size_of::<PropVertex>() % 16, 0);
        assert_eq!(PropVertex::LAYOUT.array_stride, 64);
        assert_eq!(PropVertex::ATTRIBS.len(), 5);

        assert_eq!(std::mem::size_of::<WorldPropsUniform>(), 144);
        assert_eq!(std::mem::size_of::<WorldPropsUniform>() % 16, 0);

        assert!(target_expects_linear(TextureFormat::Rgba16Float));
        assert!(target_expects_linear(TextureFormat::Bgra8UnormSrgb));
        assert!(!target_expects_linear(TextureFormat::Rgba8Unorm));
    }

    #[test]
    fn mesh_builders_emit_valid_ccw_geometry_and_unit_normals() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, _queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank world props builder test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let mut pass = FernbankWorldPropsPass::new(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )
        .expect("pass should initialize");

        // Box: 6 faces × 2 tris × 3 verts = 36 verts.
        pass.push_box(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.5, 2.2),
            Quat::from_rotation_y(0.35),
            [0.85, 0.14, 0.12],
            0.22,
            0.65,
            0.0,
            material_kind::CAR_PAINT,
        );
        assert_eq!(pass.opaque_vertex_count(), 36);

        // Ramp: 8 tris × 3 verts = 24 verts.
        pass.push_ramp(
            Vec3::new(6.0, 0.75, -4.0),
            Vec3::new(2.0, 0.75, 3.0),
            Quat::IDENTITY,
            [0.62, 0.64, 0.66],
            0.85,
            0.0,
            0.0,
            material_kind::CONCRETE,
        );
        assert_eq!(pass.opaque_vertex_count(), 36 + 24);

        // Cylinder (12 segments): 12 * (6 barrel + 3 top + 3 bot) = 144 verts.
        pass.push_cylinder(
            Vec3::new(-1.0, 0.35, 1.5),
            0.35,
            0.14,
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            12,
            [0.10, 0.10, 0.11],
            0.82,
            0.0,
            0.0,
            material_kind::TIRE_RUBBER,
        );
        assert_eq!(pass.opaque_vertex_count(), 36 + 24 + 144);

        // Verify every emitted vertex has finite positions and unit normals, and every triangle
        // has positive outward winding consistent with its vertex normals.
        for tri in pass.opaque_verts.chunks_exact(3) {
            let p0 = Vec3::from_array(tri[0].pos);
            let p1 = Vec3::from_array(tri[1].pos);
            let p2 = Vec3::from_array(tri[2].pos);
            let face_n = (p1 - p0).cross(p2 - p0);
            assert!(face_n.length() > 1e-6, "degenerate triangle emitted");
            for v in tri {
                let n = Vec3::from_array(v.normal);
                assert!(n.is_finite());
                assert!(
                    (n.length() - 1.0).abs() < 1e-4,
                    "normal must be unit length"
                );
                assert!(
                    face_n.dot(n) > 0.0,
                    "triangle winding must be CCW outward relative to vertex normal"
                );
            }
        }

        // Waterfall quad emits 6 vertices.
        pass.push_waterfall_quad(
            Vec3::new(-4.0, 24.0, -20.0),
            Vec3::new(4.0, 24.0, -20.0),
            Vec3::new(5.0, 0.0, -14.0),
            Vec3::new(-5.0, 0.0, -14.0),
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            0.45,
            0.88,
        );
        assert_eq!(pass.waterfall_vertex_count(), 6);

        pass.clear();
        assert_eq!(pass.opaque_vertex_count(), 0);
        assert_eq!(pass.waterfall_vertex_count(), 0);
    }

    #[test]
    fn fernbank_world_props_wgsl_validates_on_wgpu_device() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank world props validation device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let color_format = TextureFormat::Rgba16Float;
        let depth_format = TextureFormat::Depth32Float;

        let mut props = FernbankWorldPropsPass::new(&device, color_format, depth_format)
            .expect("FERNBANK_WORLD_PROPS_WGSL should compile both pipelines cleanly on Metal");

        let color_view = device
            .create_texture(&TextureDescriptor {
                label: Some("World props HDR test color"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: color_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let depth_view = device
            .create_texture(&TextureDescriptor {
                label: Some("World props test depth"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: depth_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let eye = Vec3::new(0.0, 4.0, 12.0);
        let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.1, 500.0)
            * Mat4::from_translation(-eye);
        let sun_dir = Vec3::new(0.55, 0.65, 0.52).normalize();

        // 1. Empty-buffer draw must be a safe no-op with zero validation errors.
        {
            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("World props empty pass"),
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
                props.upload_and_draw(&device, &queue, &mut rp, view_proj, eye, sun_dir, 1.0, 0.0);
            }
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(pollster::block_on(guard.pop()).is_none());
        }

        // 2. Populate sample deformable vehicle + wheels + stunt ramp + grind rail + snow kicker
        //    + curved ballistic waterfall curtain, and encode a full dual-pipeline render pass.
        props.clear();
        // Vehicle chassis + emissive headlights
        props.push_box(
            Vec3::new(0.0, 0.9, 0.0),
            Vec3::new(0.95, 0.42, 2.25),
            Quat::from_rotation_y(0.2),
            [0.82, 0.16, 0.14],
            0.18,
            0.72,
            0.0,
            material_kind::CAR_PAINT,
        );
        props.push_box(
            Vec3::new(0.0, 0.85, -2.28),
            Vec3::new(0.70, 0.10, 0.06),
            Quat::from_rotation_y(0.2),
            [1.0, 0.92, 0.72],
            0.10,
            0.0,
            3.5,
            material_kind::EMISSIVE_TECH,
        );
        // Vehicle wheel
        props.push_cylinder(
            Vec3::new(0.95, 0.38, 1.35),
            0.38,
            0.14,
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            16,
            [0.09, 0.09, 0.10],
            0.82,
            0.0,
            0.0,
            material_kind::TIRE_RUBBER,
        );
        // X-Tricky snow kicker ramp
        props.push_ramp(
            Vec3::new(-5.0, 1.0, -6.0),
            Vec3::new(2.5, 1.0, 3.5),
            Quat::IDENTITY,
            [0.92, 0.96, 1.0],
            0.48,
            0.0,
            0.0,
            material_kind::SNOW_PACK,
        );
        // Skate3 brushed-steel grind rail
        props.push_rail(
            Vec3::new(4.0, 0.9, -2.0),
            Vec3::new(4.0, 0.9, -10.0),
            0.055,
            10,
            [0.82, 0.86, 0.90],
            0.22,
            0.94,
            0.0,
            material_kind::BRUSHED_STEEL,
        );
        // Curved ballistic waterfall curtain (4 vertical slices)
        for i in 0..4 {
            let v0 = i as f32 / 4.0;
            let v1 = (i + 1) as f32 / 4.0;
            let y0 = 24.0 * (1.0 - v0 * v0);
            let y1 = 24.0 * (1.0 - v1 * v1);
            let z0 = -22.0 + 5.5 * v0;
            let z1 = -22.0 + 5.5 * v1;
            let w0 = 4.5 * (1.0 + 0.22 * v0 * v0);
            let w1 = 4.5 * (1.0 + 0.22 * v1 * v1);
            props.push_waterfall_quad(
                Vec3::new(-w0, y0, z0),
                Vec3::new(w0, y0, z0),
                Vec3::new(w1, y1, z1),
                Vec3::new(-w1, y1, z1),
                Vec3::new(0.0, 0.2, 0.98).normalize(),
                Vec3::new(0.0, 0.2, 0.98).normalize(),
                Vec3::new(0.0, 0.1, 0.99).normalize(),
                Vec3::new(0.0, 0.1, 0.99).normalize(),
                [0.0, v0],
                [1.0, v0],
                [1.0, v1],
                [0.0, v1],
                0.25 + 0.55 * v1,
                0.88,
            );
        }

        // Encode normal flow + flood surge passes against Rgba16Float + Depth32Float.
        for flood_surge in [0.0_f32, 0.85_f32] {
            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Fernbank world props validation pass"),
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
                    &mut rp,
                    view_proj,
                    eye,
                    sun_dir,
                    14.2,
                    flood_surge,
                );
            }
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "FernbankWorldPropsPass should produce zero Metal/wgpu validation errors (surge={flood_surge})"
            );
        }

        // 3. Verify automatic GPU vertex buffer growth when exceeding INITIAL_OPAQUE_VERTEX_CAPACITY.
        let initial_cap = props.opaque_buffer_capacity();
        for i in 0..140 {
            props.push_box(
                Vec3::new(i as f32 * 0.5, 0.5, -10.0),
                Vec3::splat(0.25),
                Quat::IDENTITY,
                [0.5, 0.5, 0.5],
                0.5,
                0.1,
                0.0,
                material_kind::GENERIC_PBR,
            );
        }
        assert!(props.opaque_vertex_count() > initial_cap);
        props.ensure_gpu_capacity(&device);
        assert!(props.opaque_buffer_capacity() >= props.opaque_vertex_count());
        assert!(props.opaque_buffer_capacity().is_power_of_two());
    }

    fn assert_valid_ccw_mesh(verts: &[PropVertex], label: &str) {
        assert!(!verts.is_empty(), "{label} should emit non-zero vertices");
        assert_eq!(
            verts.len() % 3,
            0,
            "{label} vertex count must be a multiple of 3"
        );
        for (idx, tri) in verts.chunks_exact(3).enumerate() {
            let p0 = Vec3::from_array(tri[0].pos);
            let p1 = Vec3::from_array(tri[1].pos);
            let p2 = Vec3::from_array(tri[2].pos);
            assert!(
                p0.is_finite() && p1.is_finite() && p2.is_finite(),
                "{label} tri {idx} has non-finite position"
            );
            let face_n = (p1 - p0).cross(p2 - p0);
            assert!(face_n.length() > 1e-7, "{label} tri {idx} is degenerate");
            for v in tri {
                let n = Vec3::from_array(v.normal);
                assert!(n.is_finite(), "{label} tri {idx} has non-finite normal");
                assert!(
                    (n.length() - 1.0).abs() < 1e-4,
                    "{label} tri {idx} normal must be unit length"
                );
                assert!(
                    face_n.dot(n) > 0.0,
                    "{label} tri {idx} winding must be CCW outward"
                );
            }
        }
    }

    #[test]
    fn articulated_enemies_wildlife_seagulls_and_voyager_1p_emit_valid_3d_meshes() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, _queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank Wave 29B mesh test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let mut pass = FernbankWorldPropsPass::new(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )
        .expect("pass should initialize");

        // 1. All 4 enemy archetypes × all 4 telegraph states.
        for archetype in [
            EnemyModelArchetype::BanditRaider,
            EnemyModelArchetype::ShieldSentinel,
            EnemyModelArchetype::WildWolf,
            EnemyModelArchetype::CoastalStalker,
        ] {
            for state in [
                EnemyTelegraphState::Patrol,
                EnemyTelegraphState::Windup,
                EnemyTelegraphState::Staggered,
                EnemyTelegraphState::Defeated,
            ] {
                pass.clear();
                pass.push_articulated_enemy(
                    Vec3::new(4.0, 0.0, -8.0),
                    0.65,
                    archetype,
                    state,
                    0.75,
                    3.2,
                );
                assert_valid_ccw_mesh(
                    &pass.opaque_verts,
                    &format!("enemy {archetype:?} {state:?}"),
                );
                if state == EnemyTelegraphState::Windup {
                    let has_crimson_glow = pass.opaque_verts.iter().any(|v| {
                        v.metal_emissive[2] == material_kind::EMISSIVE_TECH
                            && v.metal_emissive[1] > 2.0
                            && v.color_rough[0] > 0.8
                    });
                    assert!(
                        has_crimson_glow,
                        "windup enemy must emit crimson telegraph glow"
                    );
                }
                if state == EnemyTelegraphState::Staggered {
                    let has_cyan_glow = pass.opaque_verts.iter().any(|v| {
                        v.metal_emissive[2] == material_kind::EMISSIVE_TECH
                            && v.metal_emissive[1] > 2.0
                            && v.color_rough[2] > 0.8
                    });
                    assert!(
                        has_cyan_glow,
                        "staggered enemy must emit electric cyan glow"
                    );
                }
            }
        }

        // 2. Ocean wildlife (Dolphin & ReefFish) + Sky Seagull.
        for kind in [OceanWildlifeKind::Dolphin, OceanWildlifeKind::ReefFish] {
            pass.clear();
            pass.push_dolphin_or_fish(Vec3::new(-12.0, -0.4, -20.0), 1.1, 0.15, kind, 1.2, 4.5);
            assert_valid_ccw_mesh(&pass.opaque_verts, &format!("wildlife {kind:?}"));
        }

        pass.clear();
        pass.push_seagull(Vec3::new(8.0, 14.0, -18.0), -0.8, 0.22, 1.0, 2.1);
        assert_valid_ccw_mesh(&pass.opaque_verts, "seagull");

        // 3. All 5 Voyager 1P weapon viewmodels × all 5 optics (hipfire + ADS + recoil).
        let cam_rot = Quat::from_rotation_y(0.4) * Quat::from_rotation_x(-0.1);
        for weapon in [
            VoyagerWeaponModelKind::Carbine,
            VoyagerWeaponModelKind::MarksmanDmr,
            VoyagerWeaponModelKind::TacticalShotgun,
            VoyagerWeaponModelKind::SubmachineGun,
            VoyagerWeaponModelKind::Sidearm,
        ] {
            for optic in [
                VoyagerOpticModelKind::IronSights,
                VoyagerOpticModelKind::RedDot,
                VoyagerOpticModelKind::Holographic,
                VoyagerOpticModelKind::Acog4x,
                VoyagerOpticModelKind::Sniper8x,
            ] {
                pass.clear();
                pass.push_voyager_1p_viewmodel(
                    Vec3::new(0.0, 1.7, 5.0),
                    cam_rot,
                    weapon,
                    optic,
                    0.65,
                    0.25,
                    2.4,
                );
                assert_valid_ccw_mesh(
                    &pass.opaque_verts,
                    &format!("tactical 1P {weapon:?} + {optic:?}"),
                );
            }
        }
    }

    #[test]
    fn static_and_dynamic_dual_buffer_renders_cleanly_on_metal_wgpu() {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank static/dynamic dual-buffer test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let color_format = TextureFormat::Rgba16Float;
        let depth_format = TextureFormat::Depth32Float;
        let mut props = FernbankWorldPropsPass::new(&device, color_format, depth_format)
            .expect("pass should compile");

        assert!(!props.has_static_opaque());
        assert_eq!(props.static_opaque_vertex_count(), 0);

        // Stage static arena walls, ramps, and rails, then commit to GPU-resident static cache.
        props.push_box(
            Vec3::new(0.0, 1.0, -10.0),
            Vec3::new(3.0, 1.0, 0.4),
            Quat::IDENTITY,
            [0.58, 0.60, 0.62],
            0.85,
            0.0,
            0.0,
            material_kind::CONCRETE,
        );
        props.push_ramp(
            Vec3::new(-5.0, 0.8, -8.0),
            Vec3::new(2.0, 0.8, 3.0),
            Quat::IDENTITY,
            [0.88, 0.94, 1.0],
            0.45,
            0.0,
            0.0,
            material_kind::SNOW_PACK,
        );
        props.push_rail(
            Vec3::new(4.0, 0.9, -4.0),
            Vec3::new(4.0, 0.9, -12.0),
            0.055,
            8,
            [0.82, 0.86, 0.90],
            0.22,
            0.94,
            0.0,
            material_kind::BRUSHED_STEEL,
        );
        let expected_static = props.opaque_vertex_count();
        assert!(expected_static > 0);
        props.commit_static_opaque();

        assert!(props.has_static_opaque());
        assert_eq!(props.static_opaque_vertex_count(), expected_static);
        assert_eq!(props.opaque_vertex_count(), 0);

        let color_view = device
            .create_texture(&TextureDescriptor {
                label: Some("Static+dynamic test color"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: color_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let depth_view = device
            .create_texture(&TextureDescriptor {
                label: Some("Static+dynamic test depth"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: depth_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let eye = Vec3::new(0.0, 2.0, 6.0);
        let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.1, 400.0)
            * Mat4::from_translation(-eye);
        let sun_dir = Vec3::new(0.5, 0.7, 0.5).normalize();

        // Render two frames: frame 0 uploads static + dynamic; frame 1 clears dynamic only,
        // pushes new dynamic 3D enemy + dolphin + seagull + 1P weapon, and reuses resident static VRAM.
        for frame in 0..2 {
            props.clear();
            assert!(
                props.has_static_opaque(),
                "clear() must preserve static cache"
            );
            assert_eq!(props.static_opaque_vertex_count(), expected_static);

            let t = 1.0 + frame as f32 * 0.5;
            props.push_articulated_enemy(
                Vec3::new(0.0, 0.0, -4.0),
                0.2 * frame as f32,
                EnemyModelArchetype::ShieldSentinel,
                if frame == 0 {
                    EnemyTelegraphState::Windup
                } else {
                    EnemyTelegraphState::Staggered
                },
                0.8,
                t,
            );
            props.push_dolphin_or_fish(
                Vec3::new(-6.0, -0.3, -9.0),
                0.5,
                0.1,
                OceanWildlifeKind::Dolphin,
                1.0,
                t,
            );
            props.push_seagull(Vec3::new(5.0, 8.0, -9.0), -0.4, 0.15, 1.0, t * 4.0);
            props.push_voyager_1p_viewmodel(
                eye,
                Quat::IDENTITY,
                VoyagerWeaponModelKind::Carbine,
                VoyagerOpticModelKind::Holographic,
                0.5,
                0.1,
                t,
            );

            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Static+dynamic dual-buffer pass"),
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
                props.upload_and_draw(&device, &queue, &mut rp, view_proj, eye, sun_dir, t, 0.0);
            }
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "frame {frame} static+dynamic dual-buffer draw must produce zero Metal validation errors"
            );
            assert!(
                !props.static_opaque_dirty,
                "static buffer should be clean after upload"
            );
        }

        props.clear_static_opaque();
        assert!(!props.has_static_opaque());
        assert_eq!(props.static_opaque_vertex_count(), 0);
    }

    fn build_synthetic_fpskin01(tri_count: usize) -> Vec<u8> {
        let nv = 3usize;
        let ni = tri_count * 3;
        let mut out = Vec::with_capacity(24 + 46 + 4 + 8 + nv * 64 + ni * 4);
        out.extend_from_slice(b"FPSKIN01");
        out.extend_from_slice(&1u32.to_le_bytes()); // joints
        out.extend_from_slice(&(nv as u32).to_le_bytes());
        out.extend_from_slice(&(ni as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // np = 1
        // Joint 0: parent = -1, identity TRS, name = "root"
        out.extend_from_slice(&(-1i32 as u32).to_le_bytes());
        for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&4u16.to_le_bytes());
        out.extend_from_slice(b"root");
        // Submesh 0
        out.extend_from_slice(&901_000u32.to_le_bytes());
        out.extend_from_slice(&(ni as u32).to_le_bytes());
        // 3 vertices encoded in UE cm/Z-up -> Foreplay m/Y-up: [py*0.01, pz*0.01, -px*0.01]
        let verts_m = [
            ([0.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 1.0]),
        ];
        for (pos, norm, uv) in verts_m {
            let ue_p = [-pos[2] * 100.0, pos[0] * 100.0, pos[1] * 100.0];
            let ue_n = [-norm[2], norm[0], norm[1]];
            for f in ue_p {
                out.extend_from_slice(&f.to_le_bytes());
            }
            for f in ue_n {
                out.extend_from_slice(&f.to_le_bytes());
            }
            for f in uv {
                out.extend_from_slice(&f.to_le_bytes());
            }
            out.extend_from_slice(&65535u32.to_le_bytes());
            for _ in 0..7 {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        for _ in 0..tri_count {
            for idx in [0u32, 1, 2] {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn parse_fpskin01_static_parses_synthetic_decimates_and_loads_real_fpa() {
        // 1. Reject invalid / truncated buffers safely without panicking.
        assert!(parse_fpskin01_static(b"NOTFPA").is_none());
        let valid_small = build_synthetic_fpskin01(4);
        assert!(parse_fpskin01_static(&valid_small[..valid_small.len() - 4]).is_none());

        // 2. Parse synthetic FPSKIN01 & verify coordinate decoding + CCW triangle emission.
        let mesh = parse_fpskin01_static(&valid_small).expect("valid synthetic FPSKIN01");
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.indices.len(), 12);
        assert_eq!(mesh.submeshes.len(), 1);
        assert_eq!(mesh.submeshes[0].material_id, 901_000);
        assert!((mesh.aabb_min[0] - 0.0).abs() < 1e-4);
        assert!((mesh.aabb_max[0] - 1.0).abs() < 1e-4);
        assert!((mesh.aabb_min[2] - (-1.0)).abs() < 1e-4);

        // 3. Automatic triangle decimation when > 30,000 triangles.
        let dense = build_synthetic_fpskin01(65_000);
        let decimated = parse_fpskin01_static(&dense).expect("dense FPSKIN01 decimates cleanly");
        let kept_tris = decimated.indices.len() / 3;
        assert!(
            kept_tris > 0 && kept_tris <= MAX_COOKED_TRIS,
            "decimated triangle count must be in 1..={MAX_COOKED_TRIS}, got {kept_tris}"
        );

        // 4. Real cooked FPSKIN01 `.fpa` binary from port_mounts/fernbank/props/ when present.
        let props_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/fernbank/props");
        let challenger_path = props_dir.join("city_dodge_challenger.fpa");
        if challenger_path.is_file() {
            let bytes = std::fs::read(&challenger_path).expect("read city_dodge_challenger.fpa");
            let parsed = parse_fpskin01_static(&bytes).expect("parse city_dodge_challenger.fpa");
            assert!(parsed.positions.len() > 1000);
            assert!(parsed.indices.len() / 3 <= MAX_COOKED_TRIS);
            assert_eq!(parsed.submeshes.len(), 3);
            assert!(parsed.aabb_max[2] - parsed.aabb_min[2] > 10.0);

            // Also verify GPU library upload & cooked_pipe rendering on Metal/wgpu!
            let instance = Instance::default();
            let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .expect("Metal/wgpu adapter should be available");
            let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
                label: Some("Fernbank cooked prop GPU test device"),
                ..Default::default()
            }))
            .expect("wgpu device should initialize");
            let mut props = FernbankWorldPropsPass::new(
                &device,
                TextureFormat::Rgba16Float,
                TextureFormat::Depth32Float,
            )
            .expect("pass should compile with vs_cooked");

            // Push synthetic mesh into opaque_verts to validate CCW triangle winding.
            props.push_cooked_mesh(&mesh, Mat4::IDENTITY, None, None);
            assert_valid_ccw_mesh(&props.opaque_verts, "synthetic cooked FPSKIN01 mesh");
            props.clear();

            let loaded = props.load_cooked_props_from_dir(&device, &props_dir);
            let fluid_flux_meshes_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/fluid-flux/scene/meshes");
            if fluid_flux_meshes_dir.join("132.fpm").is_file() {
                assert_eq!(loaded, CookedMeshId::ALL.len());
                assert!(props.has_cooked_mesh(CookedMeshId::FluidFluxRevealRock1));
                assert!(props.has_cooked_mesh(CookedMeshId::FluidFluxRevealRock2));
                assert!(props.has_cooked_mesh(CookedMeshId::FluidFluxRiverRock));
                assert!(props.has_cooked_mesh(CookedMeshId::FluidFluxBoat));
                assert!(props.has_cooked_mesh(CookedMeshId::FluidFluxPalm));
            } else {
                assert!(loaded >= 15);
            }
            assert!(props.has_cooked_mesh(CookedMeshId::VehicleChallenger));
            assert!(props.has_cooked_mesh(CookedMeshId::WeaponUrgiCarbine));
            assert!(props.has_cooked_mesh(CookedMeshId::VoyagerNighthawkDrone));
            assert!(props.has_cooked_mesh(CookedMeshId::WildlifeHammerheadShark));
            assert!(props.has_cooked_mesh(CookedMeshId::SportSnowboard));
            assert!(props.has_cooked_mesh(CookedMeshId::CoastalYacht));
            assert!(
                !props.pending_tex_uploads.is_empty(),
                "loaded cooked props should queue GPU Rgba8UnormSrgb albedo texture uploads"
            );

            // Queue every available cooked mesh (textured + 1x1 white fallback) in one batch.
            for (idx, &cid) in CookedMeshId::ALL.iter().enumerate() {
                if props.has_cooked_mesh(cid) {
                    assert!(props.push_cooked_instance(
                        cid,
                        Mat4::from_translation(Vec3::new(-160.0 + idx as f32 * 4.0, 8.0, 110.0)),
                        None,
                        None,
                    ));
                }
            }

            let color_view = device
                .create_texture(&TextureDescriptor {
                    label: Some("Cooked test color"),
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
                    label: Some("Cooked test depth"),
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

            let eye = Vec3::new(-160.0, 12.0, 122.0);
            let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.1, 500.0)
                * Mat4::from_translation(-eye);
            let sun_dir = Vec3::new(0.5, 0.7, 0.5).normalize();

            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Cooked FPSKIN01 Metal validation pass"),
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
                props.upload_and_draw(&device, &queue, &mut rp, view_proj, eye, sun_dir, 1.0, 0.0);
            }
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                props.pending_tex_uploads.is_empty(),
                "pending GPU albedo texture uploads must drain after upload_and_draw"
            );
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "cooked_pipe must produce zero Metal/wgpu validation errors"
            );
        }
    }

    fn build_synthetic_fpm(tri_count: usize, sections: usize) -> Vec<u8> {
        let nv = 3usize;
        let ni = tri_count * 3;
        let np = sections.max(1);
        let base_tris = tri_count / np;
        let rem_tris = tri_count % np;
        let mut out = Vec::with_capacity(20 + np * 12 + nv * FPM_STRIDE + ni * 4);
        out.extend_from_slice(b"FPUE5MSH");
        out.extend_from_slice(&(nv as u32).to_le_bytes());
        out.extend_from_slice(&(ni as u32).to_le_bytes());
        out.extend_from_slice(&(np as u32).to_le_bytes());
        for s in 0..np {
            let sec_tris = base_tris + usize::from(s == 0) * rem_tris;
            out.extend_from_slice(&(s as u32).to_le_bytes());
            out.extend_from_slice(&(131u32 + s as u32).to_le_bytes());
            out.extend_from_slice(&((sec_tris * 3) as u32).to_le_bytes());
        }
        // Encode CCW Foreplay Y-up meters into UE cm/Z-up ([py, pz, -px] * 0.01).
        let verts_m = [
            ([0.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0]),
            ([2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
            ([0.0, 0.0, -3.0], [0.0, 1.0, 0.0], [0.0, 1.0]),
        ];
        for (pos, norm, uv) in verts_m {
            let ue_p = [-pos[2] * 100.0, pos[0] * 100.0, pos[1] * 100.0];
            let ue_n = [-norm[2], norm[0], norm[1]];
            for f in ue_p.into_iter().chain(ue_n).chain(uv) {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for _ in 0..tri_count {
            for idx in [0u32, 1, 2] {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn parse_fpm_static_parses_synthetic_decimates_and_loads_fluid_flux_fpm() {
        // 1. Reject invalid magic, truncated payload, non-triangle count, and bad section sums.
        assert!(parse_fpm_static(b"NOTFPM00").is_none());
        let small = build_synthetic_fpm(4, 1);
        assert!(parse_fpm_static(&small[..small.len() - 4]).is_none());
        let mut bad_idx = small.clone();
        let last_off = bad_idx.len() - 4;
        bad_idx[last_off..].copy_from_slice(&99u32.to_le_bytes());
        assert!(parse_fpm_static(&bad_idx).is_none());

        // 2. Decode synthetic FPUE5MSH -> Foreplay Y-up meters & verify CCW winding.
        let mesh = parse_fpm_static(&small).expect("valid synthetic FPUE5MSH");
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.indices.len(), 12);
        assert_eq!(mesh.submeshes.len(), 1);
        assert_eq!(mesh.submeshes[0].material_id, 131);
        assert!((mesh.aabb_max[0] - 2.0).abs() < 1e-4);
        assert!((mesh.aabb_min[2] - (-3.0)).abs() < 1e-4);

        // 3. Automatic stride decimation > 30,000 triangles across multiple sections.
        let dense = build_synthetic_fpm(65_000, 2);
        let decimated = parse_fpm_static(&dense).expect("dense FPUE5MSH decimates cleanly");
        let kept_tris = decimated.indices.len() / 3;
        assert!(
            kept_tris > 0 && kept_tris <= MAX_COOKED_TRIS,
            "decimated .fpm triangle count must be in 1..={MAX_COOKED_TRIS}, got {kept_tris}"
        );
        assert_eq!(decimated.submeshes.len(), 2);
        assert!(!decimated.submeshes[0].index_range.is_empty());
        assert!(!decimated.submeshes[1].index_range.is_empty());

        // 4. Clean fallback when FluidFlux .fpm directory is absent.
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("FluidFlux .fpm GPU test device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");
        let mut props = FernbankWorldPropsPass::new(
            &device,
            TextureFormat::Rgba16Float,
            TextureFormat::Depth32Float,
        )
        .expect("pass should compile");
        props.push_cooked_mesh(&mesh, Mat4::IDENTITY, None, None);
        assert_valid_ccw_mesh(&props.opaque_verts, "synthetic FPUE5MSH mesh");
        props.clear();
        assert_eq!(
            props.load_cooked_props_from_dir(&device, Path::new("/nonexistent_fluid_flux_dir")),
            0
        );

        // 5. Real FluidFlux .fpm binaries from port_mounts/port-archives/fluid-flux/scene/meshes/.
        let ff_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/fluid-flux/scene/meshes");
        let rock1_path = ff_dir.join("132.fpm");
        if rock1_path.is_file() {
            let rock1_bytes = std::fs::read(&rock1_path).expect("read 132.fpm");
            let rock1 =
                parse_fpm_static(&rock1_bytes).expect("parse 132.fpm SM_GroundRevealRock001");
            assert_eq!(rock1.indices.len() / 3, 13_536);
            assert_eq!(rock1.submeshes.len(), 1);
            assert_eq!(rock1.submeshes[0].material_id, 131);
            assert!(rock1.aabb_max[2] - rock1.aabb_min[2] > 3.0);

            let boat_bytes = std::fs::read(ff_dir.join("29.fpm")).expect("read 29.fpm");
            let boat = parse_fpm_static(&boat_bytes).expect("parse 29.fpm SM_Boat");
            assert_eq!(boat.indices.len() / 3, 904);
            assert_eq!(boat.submeshes.len(), 5);

            let palm_bytes = std::fs::read(ff_dir.join("102.fpm")).expect("read 102.fpm");
            let palm = parse_fpm_static(&palm_bytes).expect("parse 102.fpm SM_Palm");
            assert_eq!(palm.indices.len() / 3, 2_353);
            assert!(palm.aabb_max[1] - palm.aabb_min[1] > 14.0);

            let loaded = props.load_cooked_props_from_dir(&device, &ff_dir);
            assert_eq!(loaded, 5);
            let ff_ids = [
                CookedMeshId::FluidFluxRevealRock1,
                CookedMeshId::FluidFluxRevealRock2,
                CookedMeshId::FluidFluxRiverRock,
                CookedMeshId::FluidFluxBoat,
                CookedMeshId::FluidFluxPalm,
            ];
            for (idx, &cid) in ff_ids.iter().enumerate() {
                assert!(props.has_cooked_mesh(cid), "missing FluidFlux mesh {cid:?}");
                assert!(props.push_cooked_instance(
                    cid,
                    Mat4::from_translation(Vec3::new(idx as f32 * 6.0, 0.0, 0.0)),
                    None,
                    None,
                ));
            }

            let color_view = device
                .create_texture(&TextureDescriptor {
                    label: Some("FluidFlux .fpm test color"),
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
                    label: Some("FluidFlux .fpm test depth"),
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

            let eye = Vec3::new(12.0, 6.0, 18.0);
            let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.1, 500.0)
                * Mat4::from_translation(-eye);
            let sun_dir = Vec3::new(0.5, 0.7, 0.5).normalize();

            let guard = device.push_error_scope(ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("FluidFlux .fpm Metal validation pass"),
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
                props.upload_and_draw(&device, &queue, &mut rp, view_proj, eye, sun_dir, 1.0, 0.0);
            }
            queue.submit([encoder.finish()]);
            let _ = device.poll(PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "FluidFlux .fpm meshes must render cleanly on Metal with zero validation errors"
            );
        }
    }

    #[test]
    fn zone_beacons_and_triplanar_basalt_waterfall_render_cleanly_on_metal() {
        // 1. Verify sRGB mip-chain generation down to 1x1.
        let img = image::RgbaImage::from_pixel(16, 8, image::Rgba([200, 120, 60, 255]));
        let mips = build_srgb_mip_chain(img);
        assert_eq!(mips.width, 16);
        assert_eq!(mips.height, 8);
        assert_eq!(mips.mip_levels.len(), 5);
        assert_eq!(mips.mip_levels.last().expect("1x1 mip").len(), 4);

        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal/wgpu adapter should be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("Fernbank Wave 33B shader validation device"),
            ..Default::default()
        }))
        .expect("wgpu device should initialize");

        let color_format = TextureFormat::Rgba16Float;
        let depth_format = TextureFormat::Depth32Float;
        let mut props = FernbankWorldPropsPass::new(&device, color_format, depth_format)
            .expect("pass should compile with triplanar rock & zone beacon shaders");

        // 2. Non-finite beacon inputs must be safely ignored.
        props.push_zone_beacon([f32::NAN, 0.0], 10.0, [1.0, 0.5, 0.2], 1.0);
        assert_eq!(props.waterfall_vertex_count(), 0);

        // 3. Valid zone beacon emits strictly CCW outward finite triangles.
        props.push_zone_beacon([143.0, -98.0], 36.0, [0.24, 0.86, 0.72], 2.5);
        assert!(props.waterfall_vertex_count() > 100);
        assert_valid_ccw_mesh(&props.waterfall_verts, "zone sky beacon");

        // 4. Stage basalt gorge rocks, concrete barrier, snow kicker, lagoon water, and waterfall.
        props.push_box(
            Vec3::new(146.0, 4.0, -80.0),
            Vec3::new(3.0, 2.2, 2.8),
            Quat::from_rotation_y(0.4),
            [0.14, 0.19, 0.16],
            0.78,
            0.04,
            0.0,
            material_kind::GENERIC_PBR,
        );
        props.push_box(
            Vec3::new(142.0, 28.0, -88.0),
            Vec3::new(4.5, 8.0, 3.0),
            Quat::IDENTITY,
            [0.18, 0.20, 0.22],
            0.86,
            0.04,
            0.0,
            material_kind::CONCRETE,
        );
        props.push_box(
            Vec3::new(-160.0, 9.0, 110.0),
            Vec3::new(3.0, 0.8, 0.4),
            Quat::IDENTITY,
            [0.58, 0.59, 0.60],
            0.88,
            0.05,
            0.0,
            material_kind::CONCRETE,
        );
        props.push_box(
            Vec3::new(148.72, 2.35, -78.56),
            Vec3::new(10.5, 0.14, 10.5),
            Quat::IDENTITY,
            [0.06, 0.78, 0.80],
            0.08,
            0.04,
            0.28,
            material_kind::EMISSIVE_TECH,
        );
        props.push_ramp(
            Vec3::new(219.0, 95.0, 181.0),
            Vec3::new(2.5, 1.0, 4.0),
            Quat::IDENTITY,
            [0.94, 0.97, 1.0],
            0.52,
            0.0,
            0.0,
            material_kind::SNOW_PACK,
        );
        props.push_waterfall_quad(
            Vec3::new(138.0, 36.5, -88.0),
            Vec3::new(146.0, 36.5, -88.0),
            Vec3::new(152.0, 2.5, -78.5),
            Vec3::new(144.0, 2.5, -78.5),
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            Vec3::Z,
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            0.45,
            0.88,
        );

        let color_view = device
            .create_texture(&TextureDescriptor {
                label: Some("Wave 33B test color"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: color_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let depth_view = device
            .create_texture(&TextureDescriptor {
                label: Some("Wave 33B test depth"),
                size: Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: depth_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let eye = Vec3::new(143.0, 36.0, -98.0);
        let view_proj = proj::perspective(60.0_f32.to_radians(), 1.0, 0.1, 500.0)
            * Mat4::from_translation(-eye);
        let sun_dir = Vec3::new(0.55, 0.65, 0.52).normalize();

        let guard = device.push_error_scope(ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut rp = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Wave 33B basalt & beacon validation pass"),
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
            props.upload_and_draw(&device, &queue, &mut rp, view_proj, eye, sun_dir, 4.5, 0.65);
        }
        queue.submit([encoder.finish()]);
        let _ = device.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        assert!(
            pollster::block_on(guard.pop()).is_none(),
            "Triplanar basalt, concrete, snow, waterfall, and zone beacons must produce zero Metal validation errors"
        );
    }

    #[test]
    fn srgb_mip_lut_and_chain_are_bitwise_exact() {
        let lut = srgb_mip_lut();
        // Check exact parity at every threshold boundary and across 65k uniform samples + edges.
        for v in [f32::NAN, f32::NEG_INFINITY, -0.5, -0.0, 0.0, 1.0, 1.5, f32::INFINITY] {
            assert_eq!(lut.lin_to_srgb(v), raw_lin_to_srgb(v), "edge v={v}");
        }
        for &t in &lut.thresh {
            let prev = f32::from_bits(t.to_bits() - 1);
            let next = f32::from_bits(t.to_bits() + 1);
            for v in [prev, t, next] {
                assert_eq!(lut.lin_to_srgb(v), raw_lin_to_srgb(v), "boundary v={v}");
            }
        }
        for i in 0..=65_536u32 {
            let v = i as f32 / 65_536.0;
            assert_eq!(lut.lin_to_srgb(v), raw_lin_to_srgb(v), "sample i={i}");
        }
        // Check full mip chain parity against direct powf reference on even & odd dims.
        for (w, h) in [(64u32, 64), (35, 29)] {
            let raw: Vec<u8> = (0..(w * h * 4) as usize)
                .map(|i| (i.wrapping_mul(73) ^ (i >> 3)) as u8)
                .collect();
            let img = image::RgbaImage::from_raw(w, h, raw.clone()).expect("img");
            let opt = build_srgb_mip_chain(img);
            let mut ref_mips = vec![raw];
            let mut pw = w;
            let mut ph = h;
            while ref_mips.len() < opt.mip_levels.len() {
                let nw = (pw / 2).max(1);
                let nh = (ph / 2).max(1);
                let prev = ref_mips.last().unwrap();
                let mut next = vec![0u8; (nw * nh * 4) as usize];
                for y in 0..nh {
                    let sy0 = (y * 2).min(ph - 1);
                    let sy1 = (y * 2 + 1).min(ph - 1);
                    for x in 0..nw {
                        let sx0 = (x * 2).min(pw - 1);
                        let sx1 = (x * 2 + 1).min(pw - 1);
                        let (mut lr, mut lg, mut lb, mut la) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for (px, py) in [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)] {
                            let off = ((py * pw + px) * 4) as usize;
                            lr += (prev[off] as f32 / 255.0).powf(2.2);
                            lg += (prev[off + 1] as f32 / 255.0).powf(2.2);
                            lb += (prev[off + 2] as f32 / 255.0).powf(2.2);
                            la += f32::from(prev[off + 3]) * (1.0 / 255.0);
                        }
                        let out_off = ((y * nw + x) * 4) as usize;
                        next[out_off] = raw_lin_to_srgb(lr * 0.25);
                        next[out_off + 1] = raw_lin_to_srgb(lg * 0.25);
                        next[out_off + 2] = raw_lin_to_srgb(lb * 0.25);
                        next[out_off + 3] = ((la * 0.25 * 255.0) + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
                ref_mips.push(next);
                pw = nw;
                ph = nh;
            }
            assert_eq!(opt.mip_levels, ref_mips, "dim=({w},{h})");
        }
    }
}
