// SPDX-License-Identifier: MPL-2.0
//! Recycled-asset (`.fpa` `FPSKIN01`/`FPSKIN02` + `.glb`) & procedural-fallback mesh bank
//! for Fernbank Island (`PropMeshBank`).
//!
//! Zero `unsafe` code. Never panics when external assets are absent — every `PropKind`
//! has a crisp procedural fallback silhouette.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::TAU;
use std::path::Path;

use bevy_math::{Mat4, Vec2, Vec3, Vec4};

use super::types::{
    IslandVertex, MAT_CHARACTER_SKIN, MAT_DARK_GUNMETAL, MAT_EMISSIVE_AMBER, MAT_EMISSIVE_CRIMSON,
    MAT_EMISSIVE_CYAN, MAT_MOUNTED_VEHICLE, MAT_SPIDER_CHITIN, MAT_TIMBER_DOCK, MAT_VEHICLE_PAINT,
    rgba_u8,
};

const MAX_RECYCLED_TRIANGLES: usize = 20_000;
const MAX_RECYCLED_CAR_TRIANGLES: usize = 120_000;
const FPSKIN01_STRIDE: usize = 64;
const FPSKIN02_STRIDE: usize = 80;
const FPSKIN_MAX_VERTS: usize = 1_000_000;
const FPSKIN_MAX_INDICES: usize = 6_000_000;

/// Dynamic prop / character / creature archetypes rendered via instancing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropKind {
    SportsCar,
    Boat,
    Yacht,
    Surfboard,
    BeachNpc,
    HammerheadShark,
    SpiderMonster,
    WeaponRifle,
    WingsuitPlayer,
}

impl PropKind {
    pub const ALL: [Self; 9] = [
        Self::SportsCar,
        Self::Boat,
        Self::Yacht,
        Self::Surfboard,
        Self::BeachNpc,
        Self::HammerheadShark,
        Self::SpiderMonster,
        Self::WeaponRifle,
        Self::WingsuitPlayer,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SportsCar => "SportsCar",
            Self::Boat => "Boat",
            Self::Yacht => "Yacht",
            Self::Surfboard => "Surfboard",
            Self::BeachNpc => "BeachNpc",
            Self::HammerheadShark => "HammerheadShark",
            Self::SpiderMonster => "SpiderMonster",
            Self::WeaponRifle => "WeaponRifle",
            Self::WingsuitPlayer => "WingsuitPlayer",
        }
    }
}

/// Telemetry record describing how a `PropKind` mesh was populated.
#[derive(Clone, Debug)]
pub struct PropLoadRecord {
    pub kind: PropKind,
    pub source: String,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub is_recycled: bool,
}

/// Mesh bank holding one GPU-ready `(Vec<IslandVertex>, Vec<u32>)` per `PropKind`.
#[derive(Clone, Debug)]
pub struct PropMeshBank {
    entries: Vec<(PropKind, Vec<IslandVertex>, Vec<u32>)>,
    records: Vec<PropLoadRecord>,
}

impl PropMeshBank {
    /// Load recycled `.fpa` / `.glb` meshes from disk where available, falling back cleanly
    /// to procedural silhouettes for any missing or unreadable asset.
    #[must_use]
    pub fn load_with_fallbacks() -> Self {
        Self::load(false)
    }

    pub(super) fn load_for_paved_causeway() -> Self {
        Self::load(true)
    }

    fn load(paved_causeway: bool) -> Self {
        let mut entries = Vec::with_capacity(PropKind::ALL.len());
        let mut records = Vec::with_capacity(PropKind::ALL.len());

        for kind in PropKind::ALL {
            let authored_car = (paved_causeway && kind == PropKind::SportsCar)
                .then(load_rain_601)
                .flatten();
            let (verts, indices, source, is_recycled) =
                authored_car.unwrap_or_else(|| load_or_build_prop(kind));
            records.push(PropLoadRecord {
                kind,
                source,
                vertex_count: verts.len(),
                triangle_count: indices.len() / 3,
                is_recycled,
            });
            entries.push((kind, verts, indices));
        }

        Self { entries, records }
    }

    /// Build a purely procedural bank (fast, deterministic, zero filesystem I/O; ideal for unit tests).
    #[must_use]
    pub fn procedural_only() -> Self {
        let mut entries = Vec::with_capacity(PropKind::ALL.len());
        let mut records = Vec::with_capacity(PropKind::ALL.len());

        for kind in PropKind::ALL {
            let (verts, indices) = build_procedural_prop(kind);
            records.push(PropLoadRecord {
                kind,
                source: "procedural-fallback".to_owned(),
                vertex_count: verts.len(),
                triangle_count: indices.len() / 3,
                is_recycled: false,
            });
            entries.push((kind, verts, indices));
        }

        Self { entries, records }
    }

    #[must_use]
    pub fn meshes(&self) -> &[(PropKind, Vec<IslandVertex>, Vec<u32>)] {
        &self.entries
    }

    #[must_use]
    pub fn get(&self, kind: PropKind) -> Option<(&[IslandVertex], &[u32])> {
        self.entries
            .iter()
            .find(|(k, _, _)| *k == kind)
            .map(|(_, v, i)| (v.as_slice(), i.as_slice()))
    }

    #[must_use]
    pub fn records(&self) -> &[PropLoadRecord] {
        &self.records
    }

    /// Human-readable inventory summary of recycled vs procedural prop meshes.
    #[must_use]
    pub fn report(&self) -> String {
        let recycled_count = self.records.iter().filter(|r| r.is_recycled).count();
        let mut out = format!(
            "Fernbank PropMeshBank ({recycled_count}/{} recycled, {} procedural fallback):\n",
            self.records.len(),
            self.records.len().saturating_sub(recycled_count)
        );
        for rec in &self.records {
            let tag = if rec.is_recycled {
                "RECYCLED"
            } else {
                "FALLBACK"
            };
            out.push_str(&format!(
                "  [{tag}] {:<16} | {:>6} verts | {:>6} tris | {}\n",
                rec.kind.label(),
                rec.vertex_count,
                rec.triangle_count,
                rec.source
            ));
        }
        out
    }
}

struct PropSpec {
    candidates: &'static [&'static str],
    target_extent_m: f32,
    ground_align: bool,
    material_id: u32,
    tint: [u8; 4],
    wetness: f32,
}

fn prop_spec(kind: PropKind) -> PropSpec {
    match kind {
        PropKind::SportsCar => PropSpec {
            candidates: &[
                "port_mounts/fernbank/props/city_bmw1m.fpa",
                "port_mounts/fernbank/props/city_dodge_challenger.fpa",
                "port_mounts/fernbank/props/city_bmw1m.glb",
                "port_mounts/fernbank/props/city_dodge_challenger.glb",
            ],
            target_extent_m: 4.35,
            ground_align: true,
            material_id: MAT_VEHICLE_PAINT,
            tint: rgba_u8(216, 48, 56, 255),
            wetness: 0.15,
        },
        PropKind::Boat => PropSpec {
            candidates: &[
                "port_mounts/fernbank/props/dva_waveracer.fpa",
                "/Users/xmacbookm5/Projects/suprasurfer/game/public/models/dva_waveracer.glb",
                "port_mounts/fernbank/props/coastal_yacht.fpa",
            ],
            target_extent_m: 5.4,
            ground_align: false,
            material_id: MAT_VEHICLE_PAINT,
            tint: rgba_u8(240, 246, 250, 255),
            wetness: 0.55,
        },
        PropKind::Yacht => PropSpec {
            candidates: &[
                "port_mounts/fernbank/props/coastal_yacht.fpa",
                "port_mounts/fernbank/props/coastal_yacht.glb",
            ],
            target_extent_m: 13.5,
            ground_align: false,
            material_id: MAT_VEHICLE_PAINT,
            tint: rgba_u8(248, 248, 245, 255),
            wetness: 0.35,
        },
        PropKind::Surfboard => PropSpec {
            candidates: &[
                "port_mounts/fernbank/props/simple_surfboard.fpa",
                "port_mounts/fernbank/props/buoy.fpa",
            ],
            target_extent_m: 2.25,
            ground_align: false,
            material_id: MAT_VEHICLE_PAINT,
            tint: rgba_u8(46, 214, 224, 255),
            wetness: 0.70,
        },
        PropKind::BeachNpc => PropSpec {
            candidates: &[
                "port_mounts/fernbank/props/hawaiian_shirt_man_rig.fpa",
                "port_mounts/fernbank/props/casual_woman_rigged.fpa",
                "port_mounts/fernbank/props/athletic_man_rigged.fpa",
                "/Users/xmacbookm5/Projects/suprasurfer/meshy/summer_girl_rigged.glb",
                "/Users/xmacbookm5/Projects/suprasurfer/meshy/hawaiian_shirt_man_rigged.glb",
                "/Users/xmacbookm5/Projects/suprasurfer/meshy/tropical_girl_rigged.glb",
                "/Users/xmacbookm5/Projects/suprasurfer/meshy/Rigged Man in Swim Trunks.glb",
                "/Users/xmacbookm5/Projects/suprasurfer/meshy/Casual Woman Rigged.glb",
            ],
            target_extent_m: 1.78,
            ground_align: true,
            material_id: MAT_CHARACTER_SKIN,
            tint: rgba_u8(236, 206, 182, 255),
            wetness: 0.08,
        },
        PropKind::HammerheadShark => PropSpec {
            candidates: &[
                "port_mounts/fernbank/props/great_hammerhead_shark.fpa",
                "/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/model_73a_-_great_hammerhead_shark.glb",
                "port_mounts/fernbank/props/hammerhead_rigged.fpa",
            ],
            target_extent_m: 3.8,
            ground_align: false,
            material_id: MAT_DARK_GUNMETAL,
            tint: rgba_u8(122, 138, 156, 255),
            wetness: 0.90,
        },
        PropKind::SpiderMonster => PropSpec {
            candidates: &[],
            target_extent_m: 2.8,
            ground_align: true,
            material_id: MAT_SPIDER_CHITIN,
            tint: rgba_u8(54, 42, 62, 255),
            wetness: 0.40,
        },
        PropKind::WeaponRifle => PropSpec {
            candidates: &[
                "port_mounts/fernbank/props/voyager_urgi_carbine.fpa",
                "port_mounts/fernbank/props/voyager_mp7_smg.fpa",
            ],
            target_extent_m: 0.95,
            ground_align: false,
            material_id: MAT_DARK_GUNMETAL,
            tint: rgba_u8(78, 86, 98, 255),
            wetness: 0.10,
        },
        PropKind::WingsuitPlayer => PropSpec {
            candidates: &[],
            target_extent_m: 1.9,
            ground_align: false,
            material_id: MAT_VEHICLE_PAINT,
            tint: rgba_u8(242, 114, 52, 255),
            wetness: 0.05,
        },
    }
}

fn load_rain_601() -> Option<(Vec<IslandVertex>, Vec<u32>, String, bool)> {
    let override_path = std::env::var_os("FP_FERNBANK_601_GLB").map(std::path::PathBuf::from);
    let mounted = std::path::PathBuf::from("port_mounts/mrsdaisy/rain-601-assemblies.glb");
    let original = std::env::var_os("HOME").map(|home| {
        std::path::PathBuf::from(home).join("Projects/j3games/raingame/berlin/public/car.glb")
    });
    let spec = prop_spec(PropKind::SportsCar);
    for path in override_path.into_iter().chain([mounted]).chain(original) {
        if let Some((vertices, indices)) =
            load_glb_to_island_mesh(&path, &spec, Some(MAX_RECYCLED_CAR_TRIANGLES), true)
        {
            let name = path.file_name()?.to_string_lossy();
            return Some((vertices, indices, format!("RainGame 601: {name}"), true));
        }
    }
    None
}

fn load_or_build_prop(kind: PropKind) -> (Vec<IslandVertex>, Vec<u32>, String, bool) {
    let spec = prop_spec(kind);
    // A thin car shell needs whole triangles to stay opaque. Use a bounded
    // intact prop or try the next candidate.
    let whole_mesh_limit = (kind == PropKind::SportsCar).then_some(MAX_RECYCLED_CAR_TRIANGLES);
    for &path_str in spec.candidates {
        let path = Path::new(path_str);
        if !path.is_file() {
            continue;
        }
        let loaded = if path_str.ends_with(".fpa") {
            load_fpa_to_island_mesh(path, &spec, whole_mesh_limit)
        } else if path_str.ends_with(".glb") {
            load_glb_to_island_mesh(path, &spec, whole_mesh_limit, false)
        } else {
            None
        };
        if let Some((verts, indices)) = loaded {
            if !verts.is_empty() && indices.len() >= 3 {
                let prefix = if path_str.ends_with(".fpa") {
                    "recycled-fpa"
                } else {
                    "recycled-glb"
                };
                return (verts, indices, format!("{prefix}:{path_str}"), true);
            }
        }
    }

    let (verts, indices) = build_procedural_prop(kind);
    (verts, indices, "procedural-fallback".to_owned(), false)
}

// ============================================================================
// Recycled Asset Loaders (.fpa FPSKIN01/02 + .glb)
// ============================================================================

fn take_bytes<'a>(cur: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    if cur.len() < len {
        return None;
    }
    let (head, tail) = cur.split_at(len);
    *cur = tail;
    Some(head)
}

fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn read_i32_le(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn load_fpa_to_island_mesh(
    path: &Path,
    spec: &PropSpec,
    whole_mesh_limit: Option<usize>,
) -> Option<(Vec<IslandVertex>, Vec<u32>)> {
    let bytes = std::fs::read(path).ok()?;
    let mut cur = bytes.as_slice();
    let magic = take_bytes(&mut cur, 8)?;
    let stride = match magic {
        b"FPSKIN01" => FPSKIN01_STRIDE,
        b"FPSKIN02" => FPSKIN02_STRIDE,
        _ => return None,
    };

    let joints_count = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let nv = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let ni = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let np = read_u32_le(take_bytes(&mut cur, 4)?) as usize;

    if joints_count == 0
        || joints_count > 512
        || nv == 0
        || nv > FPSKIN_MAX_VERTS
        || ni < 3
        || ni > FPSKIN_MAX_INDICES
        || ni % 3 != 0
        || whole_mesh_limit.is_some_and(|limit| ni / 3 > limit)
        || np == 0
        || np > 256
    {
        return None;
    }

    // Skip skeleton joint records.
    for i in 0..joints_count {
        let hdr = take_bytes(&mut cur, 44)?;
        let parent = read_i32_le(&hdr[0..4]);
        if parent >= i as i32 || parent < if i == 0 { -1 } else { 0 } {
            return None;
        }
        let nb = take_bytes(&mut cur, 2)?;
        let nlen = u16::from_le_bytes([nb[0], nb[1]]) as usize;
        let _name = take_bytes(&mut cur, nlen)?;
    }

    // Skip section table.
    let mut ix_sum = 0usize;
    for _ in 0..np {
        let _mat_id = read_u32_le(take_bytes(&mut cur, 4)?);
        let count = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
        if count % 3 != 0 {
            return None;
        }
        ix_sum = ix_sum.checked_add(count)?;
    }
    if ix_sum != ni {
        return None;
    }

    let v_bytes = take_bytes(&mut cur, nv.checked_mul(stride)?)?;
    let ix_bytes = take_bytes(&mut cur, ni.checked_mul(4)?)?;

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);

    for row in v_bytes.chunks_exact(stride) {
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
        let u = read_f32_le(&row[24..28]);
        let v = read_f32_le(&row[28..32]);
        positions.push(p);
        normals.push(n);
        uvs.push(Vec2::new(
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ));
    }

    let mut raw_indices = Vec::with_capacity(ni);
    for chunk in ix_bytes.chunks_exact(4) {
        let idx = read_u32_le(chunk);
        if (idx as usize) >= nv {
            return None;
        }
        raw_indices.push(idx);
    }

    normalize_and_pack_mesh(
        positions,
        normals,
        uvs,
        raw_indices,
        spec,
        whole_mesh_limit,
        None,
    )
}

#[derive(Clone, Copy)]
struct GltfAppearance {
    rgb: [f32; 3],
    roughness: f32,
    metallic: f32,
}

/// The existing opaque tropical broadleaf has modeled leaves and embedded bark
/// and leaf albedo. Keep its triangles and sample its albedo for this renderer's
/// vertex-color material path.
pub(super) fn load_coastal_pachira(variant: &str) -> Option<(Vec<IslandVertex>, Vec<u32>)> {
    let local = std::env::var_os("FP_FERNBANK_PACHIRA_GLB").map(std::path::PathBuf::from);
    let mounted = std::path::PathBuf::from("port_mounts/fernbank/props/coastal_pachira_tree.glb");
    let donor = std::env::var_os("HOME").map(|home| {
        std::path::PathBuf::from(home)
            .join("Projects/suprasurfer/assets/vegetation/polyhaven/pachira_aquatica_01.glb")
    });
    let spec = PropSpec {
        candidates: &[],
        target_extent_m: 4.0,
        ground_align: true,
        material_id: MAT_MOUNTED_VEHICLE,
        tint: [255; 4],
        wetness: 0.0,
    };
    local
        .into_iter()
        .chain([mounted])
        .chain(donor)
        .find_map(|path| {
            load_glb_to_island_mesh_roots(&path, &spec, Some(24_000), true, Some(variant))
        })
}

fn load_glb_to_island_mesh(
    path: &Path,
    spec: &PropSpec,
    whole_mesh_limit: Option<usize>,
    preserve_appearance: bool,
) -> Option<(Vec<IslandVertex>, Vec<u32>)> {
    load_glb_to_island_mesh_roots(path, spec, whole_mesh_limit, preserve_appearance, None)
}

fn load_glb_to_island_mesh_roots(
    path: &Path,
    spec: &PropSpec,
    whole_mesh_limit: Option<usize>,
    preserve_appearance: bool,
    root_suffix: Option<&str>,
) -> Option<(Vec<IslandVertex>, Vec<u32>)> {
    let bytes = std::fs::read(path).ok()?;
    let gltf = foreplay_assets::parse_gltf_from_slice_checked(&bytes).ok()?;
    let blob = gltf.blob.as_deref()?;

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut appearances = Vec::new();
    let mut albedo_images = Vec::new();
    if preserve_appearance {
        albedo_images.resize_with(gltf.images().len(), || None);
        for material in gltf.materials() {
            let Some(texture) = material.pbr_metallic_roughness().base_color_texture() else {
                continue;
            };
            let source = texture.texture().source();
            let slot = &mut albedo_images[source.index()];
            if slot.is_none()
                && let gltf::image::Source::View { view, .. } = source.source()
                && let Some(encoded) =
                    blob.get(view.offset()..view.offset().saturating_add(view.length()))
            {
                *slot = image::load_from_memory(encoded)
                    .ok()
                    .map(|decoded| decoded.to_rgb8());
            }
        }
    }

    let scenes: Vec<gltf::Scene<'_>> = if let Some(default_scene) = gltf.default_scene() {
        vec![default_scene]
    } else {
        gltf.scenes().collect()
    };

    for scene in scenes {
        for node in scene.nodes() {
            if root_suffix
                .is_some_and(|suffix| !node.name().is_some_and(|name| name.ends_with(suffix)))
            {
                continue;
            }
            collect_gltf_node(
                &node,
                Mat4::IDENTITY,
                blob,
                &mut positions,
                &mut normals,
                &mut uvs,
                &mut indices,
                &mut appearances,
                &albedo_images,
            );
        }
    }

    if positions.is_empty() || indices.len() < 3 {
        return None;
    }

    normalize_and_pack_mesh(
        positions,
        normals,
        uvs,
        indices,
        spec,
        whole_mesh_limit,
        preserve_appearance.then_some(appearances.as_slice()),
    )
}

fn collect_gltf_node(
    node: &gltf::Node<'_>,
    parent_xform: Mat4,
    blob: &[u8],
    positions: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
    uvs: &mut Vec<Vec2>,
    indices: &mut Vec<u32>,
    appearances: &mut Vec<GltfAppearance>,
    albedo_images: &[Option<image::RgbImage>],
) {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_xform * local;

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            if !matches!(
                prim.mode(),
                gltf::mesh::Mode::Triangles
                    | gltf::mesh::Mode::TriangleStrip
                    | gltf::mesh::Mode::TriangleFan
            ) {
                continue;
            }
            let reader = prim.reader(|buf| match buf.source() {
                gltf::buffer::Source::Bin => Some(blob),
                gltf::buffer::Source::Uri(_) => None,
            });
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let base = positions.len() as u32;
            let raw_pos: Vec<[f32; 3]> = pos_iter.collect();
            let raw_norm: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; raw_pos.len()]);
            let raw_uv: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; raw_pos.len()]);

            let material = prim.material().pbr_metallic_roughness();
            let [r, g, b, _] = material.base_color_factor();
            let appearance = GltfAppearance {
                rgb: [r, g, b],
                roughness: material.roughness_factor(),
                metallic: material.metallic_factor(),
            };
            let albedo = material.base_color_texture().and_then(|texture| {
                albedo_images
                    .get(texture.texture().source().index())?
                    .as_ref()
            });
            for i in 0..raw_pos.len() {
                let p = world.transform_point3(Vec3::from_array(raw_pos[i]));
                let n = world
                    .transform_vector3(Vec3::from_array(
                        raw_norm.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    ))
                    .try_normalize()
                    .unwrap_or(Vec3::Y);
                let uv = Vec2::from_array(raw_uv.get(i).copied().unwrap_or([0.0, 0.0]));
                positions.push(if p.is_finite() { p } else { Vec3::ZERO });
                normals.push(n);
                uvs.push(if uv.is_finite() { uv } else { Vec2::ZERO });
                let mut vertex_appearance = appearance;
                if let Some(albedo) = albedo
                    && uv.is_finite()
                    && albedo.width() > 0
                    && albedo.height() > 0
                {
                    let x = (uv.x.rem_euclid(1.0) * albedo.width() as f32) as u32;
                    let y = (uv.y.rem_euclid(1.0) * albedo.height() as f32) as u32;
                    let texel =
                        albedo.get_pixel(x.min(albedo.width() - 1), y.min(albedo.height() - 1));
                    for (channel, srgb) in vertex_appearance.rgb.iter_mut().zip(texel.0) {
                        let s = f32::from(srgb) / 255.0;
                        *channel *= if s <= 0.04045 {
                            s / 12.92
                        } else {
                            ((s + 0.055) / 1.055).powf(2.4)
                        };
                    }
                }
                appearances.push(vertex_appearance);
            }

            let prim_indices: Vec<u32> = if let Some(idx_reader) = reader.read_indices() {
                idx_reader.into_u32().map(|i| base + i).collect()
            } else {
                (0..raw_pos.len() as u32).map(|i| base + i).collect()
            };

            match prim.mode() {
                gltf::mesh::Mode::Triangles => {
                    let count = (prim_indices.len() / 3) * 3;
                    indices.extend_from_slice(&prim_indices[..count]);
                }
                gltf::mesh::Mode::TriangleStrip => {
                    for w in 0..prim_indices.len().saturating_sub(2) {
                        if w % 2 == 0 {
                            indices.extend_from_slice(&[
                                prim_indices[w],
                                prim_indices[w + 1],
                                prim_indices[w + 2],
                            ]);
                        } else {
                            indices.extend_from_slice(&[
                                prim_indices[w + 1],
                                prim_indices[w],
                                prim_indices[w + 2],
                            ]);
                        }
                    }
                }
                gltf::mesh::Mode::TriangleFan => {
                    if prim_indices.len() >= 3 {
                        let root = prim_indices[0];
                        for w in 1..prim_indices.len() - 1 {
                            indices.extend_from_slice(&[
                                root,
                                prim_indices[w],
                                prim_indices[w + 1],
                            ]);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for child in node.children() {
        collect_gltf_node(
            &child,
            world,
            blob,
            positions,
            normals,
            uvs,
            indices,
            appearances,
            albedo_images,
        );
    }
}

fn normalize_and_pack_mesh(
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    raw_indices: Vec<u32>,
    spec: &PropSpec,
    whole_mesh_limit: Option<usize>,
    appearances: Option<&[GltfAppearance]>,
) -> Option<(Vec<IslandVertex>, Vec<u32>)> {
    // Compute AABB and uniform scale to fit target_extent_m cleanly.
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &p in &positions {
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let size = (max_p - min_p).max(Vec3::splat(1e-4));
    let max_dim = size.x.max(size.y).max(size.z).max(1e-4);
    let scale = spec.target_extent_m / max_dim;
    let center_xz = Vec2::new((min_p.x + max_p.x) * 0.5, (min_p.z + max_p.z) * 0.5);
    let ref_y = if spec.ground_align {
        min_p.y
    } else {
        (min_p.y + max_p.y) * 0.5
    };

    let tri_count = raw_indices.len() / 3;
    let step = if let Some(limit) = whole_mesh_limit {
        if tri_count > limit {
            return None;
        }
        1
    } else {
        (tri_count / MAX_RECYCLED_TRIANGLES).max(1)
    };

    let mut out_verts = Vec::new();
    let mut out_indices = Vec::new();
    let mut remap = vec![u32::MAX; positions.len()];

    for t in (0..tri_count).step_by(step) {
        let tri = [
            raw_indices[t * 3],
            raw_indices[t * 3 + 1],
            raw_indices[t * 3 + 2],
        ];
        if tri.iter().any(|&i| (i as usize) >= positions.len()) {
            continue;
        }
        for &old_idx in &tri {
            let slot = &mut remap[old_idx as usize];
            if *slot == u32::MAX {
                let p_raw = positions[old_idx as usize];
                let p = Vec3::new(
                    (p_raw.x - center_xz.x) * scale,
                    (p_raw.y - ref_y) * scale,
                    (p_raw.z - center_xz.y) * scale,
                );
                let n = normals[old_idx as usize];
                let uv = uvs[old_idx as usize];
                let ao = (0.65 + 0.35 * ((p.y / spec.target_extent_m.max(0.5)).clamp(0.0, 1.0)))
                    .clamp(0.45, 1.0);
                let (material, response, tint) = match appearances {
                    Some(source) => {
                        let appearance = source[old_idx as usize];
                        let [r, g, b] = appearance.rgb;
                        let pack = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                        (
                            MAT_MOUNTED_VEHICLE,
                            appearance.roughness,
                            [pack(r), pack(g), pack(b), pack(appearance.metallic)],
                        )
                    }
                    None => (spec.material_id, spec.wetness, spec.tint),
                };
                *slot = out_verts.len() as u32;
                out_verts.push(IslandVertex::new(p, n, material, uv, response, ao, tint));
            }
            out_indices.push(*slot);
        }
    }

    Some((out_verts, out_indices))
}

// ============================================================================
// Crisp Procedural Fallback Mesh Builders
// ============================================================================

struct MeshBuilder {
    verts: Vec<IslandVertex>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            verts: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn finish(self) -> (Vec<IslandVertex>, Vec<u32>) {
        (self.verts, self.indices)
    }

    fn push_quad(
        &mut self,
        a: Vec3,
        b: Vec3,
        c: Vec3,
        d: Vec3,
        mat: u32,
        wetness: f32,
        rgba: [u8; 4],
    ) {
        let n = (b - a).cross(c - a).try_normalize().unwrap_or(Vec3::Y);
        let base = self.verts.len() as u32;
        self.verts.push(IslandVertex::new(
            a,
            n,
            mat,
            Vec2::new(0.0, 0.0),
            wetness,
            0.9,
            rgba,
        ));
        self.verts.push(IslandVertex::new(
            b,
            n,
            mat,
            Vec2::new(1.0, 0.0),
            wetness,
            0.9,
            rgba,
        ));
        self.verts.push(IslandVertex::new(
            c,
            n,
            mat,
            Vec2::new(1.0, 1.0),
            wetness,
            0.9,
            rgba,
        ));
        self.verts.push(IslandVertex::new(
            d,
            n,
            mat,
            Vec2::new(0.0, 1.0),
            wetness,
            0.9,
            rgba,
        ));
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn push_box(&mut self, center: Vec3, half: Vec3, mat: u32, wetness: f32, rgba: [u8; 4]) {
        let (x0, x1) = (center.x - half.x, center.x + half.x);
        let (y0, y1) = (center.y - half.y, center.y + half.y);
        let (z0, z1) = (center.z - half.z, center.z + half.z);
        // +Y top
        self.push_quad(
            Vec3::new(x0, y1, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y1, z0),
            Vec3::new(x0, y1, z0),
            mat,
            wetness,
            rgba,
        );
        // -Y bottom
        self.push_quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y0, z1),
            Vec3::new(x0, y0, z1),
            mat,
            wetness,
            rgba,
        );
        // +Z front
        self.push_quad(
            Vec3::new(x0, y0, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x0, y1, z1),
            mat,
            wetness,
            rgba,
        );
        // -Z back
        self.push_quad(
            Vec3::new(x1, y0, z0),
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y1, z0),
            Vec3::new(x1, y1, z0),
            mat,
            wetness,
            rgba,
        );
        // +X right
        self.push_quad(
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y1, z0),
            Vec3::new(x1, y1, z1),
            mat,
            wetness,
            rgba,
        );
        // -X left
        self.push_quad(
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y1, z1),
            Vec3::new(x0, y1, z0),
            mat,
            wetness,
            rgba,
        );
    }

    fn push_ellipsoid(
        &mut self,
        center: Vec3,
        radii: Vec3,
        segs: usize,
        rings: usize,
        mat: u32,
        wetness: f32,
        rgba: [u8; 4],
    ) {
        let base = self.verts.len() as u32;
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = v * std::f32::consts::PI;
            let (sp, cp) = phi.sin_cos();
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let theta = u * TAU;
                let (st, ct) = theta.sin_cos();
                let dir = Vec3::new(sp * ct, cp, sp * st);
                let pos = center + dir * radii;
                let n = (dir / radii.max(Vec3::splat(1e-3))).normalize_or_zero();
                self.verts.push(IslandVertex::new(
                    pos,
                    n,
                    mat,
                    Vec2::new(u, v),
                    wetness,
                    0.85,
                    rgba,
                ));
            }
        }
        let stride = (segs + 1) as u32;
        for r in 0..rings as u32 {
            for s in 0..segs as u32 {
                let i0 = base + r * stride + s;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                self.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
    }

    fn push_cylinder_axis(
        &mut self,
        a: Vec3,
        b: Vec3,
        r_a: f32,
        r_b: f32,
        segs: usize,
        mat: u32,
        wetness: f32,
        rgba: [u8; 4],
    ) {
        let axis = b - a;
        let len = axis.length();
        if len < 1e-4 {
            return;
        }
        let dir = axis / len;
        let up_ref = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u_ax = dir.cross(up_ref).normalize_or_zero();
        let v_ax = dir.cross(u_ax).normalize_or_zero();

        let base = self.verts.len() as u32;
        for i in 0..=segs {
            let frac = i as f32 / segs as f32;
            let (st, ct) = (frac * TAU).sin_cos();
            let radial = u_ax * ct + v_ax * st;
            self.verts.push(IslandVertex::new(
                a + radial * r_a,
                radial,
                mat,
                Vec2::new(frac, 0.0),
                wetness,
                0.85,
                rgba,
            ));
            self.verts.push(IslandVertex::new(
                b + radial * r_b,
                radial,
                mat,
                Vec2::new(frac, 1.0),
                wetness,
                0.85,
                rgba,
            ));
        }
        for i in 0..segs as u32 {
            let i0 = base + i * 2;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            let i3 = i0 + 3;
            self.indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
}

fn build_procedural_prop(kind: PropKind) -> (Vec<IslandVertex>, Vec<u32>) {
    match kind {
        PropKind::SportsCar => build_sports_car(),
        PropKind::Boat => build_speedboat(),
        PropKind::Yacht => build_yacht(),
        PropKind::Surfboard => build_surfboard(),
        PropKind::BeachNpc => build_beach_npc(),
        PropKind::HammerheadShark => build_hammerhead_shark(),
        PropKind::SpiderMonster => build_spider_monster(),
        PropKind::WeaponRifle => build_weapon_rifle(),
        PropKind::WingsuitPlayer => build_wingsuit_player(),
    }
}

fn build_sports_car() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let paint = rgba_u8(224, 44, 54, 255);
    let cabin = rgba_u8(34, 42, 54, 255);
    let tire = rgba_u8(26, 28, 32, 255);
    let light_front = rgba_u8(255, 240, 190, 255);
    let light_rear = rgba_u8(255, 40, 44, 255);

    // Lower body + front hood + rear deck (-Z is forward).
    b.push_box(
        Vec3::new(0.0, 0.56, 0.0),
        Vec3::new(0.92, 0.28, 2.15),
        MAT_VEHICLE_PAINT,
        0.15,
        paint,
    );
    b.push_box(
        Vec3::new(0.0, 0.94, 0.18),
        Vec3::new(0.74, 0.24, 1.05),
        MAT_DARK_GUNMETAL,
        0.20,
        cabin,
    );
    // Rear wing spoiler.
    b.push_box(
        Vec3::new(0.0, 0.98, 1.92),
        Vec3::new(0.88, 0.05, 0.22),
        MAT_DARK_GUNMETAL,
        0.15,
        tire,
    );
    // Headlights & taillights.
    b.push_box(
        Vec3::new(-0.62, 0.60, -2.16),
        Vec3::new(0.18, 0.08, 0.04),
        MAT_EMISSIVE_AMBER,
        0.0,
        light_front,
    );
    b.push_box(
        Vec3::new(0.62, 0.60, -2.16),
        Vec3::new(0.18, 0.08, 0.04),
        MAT_EMISSIVE_AMBER,
        0.0,
        light_front,
    );
    b.push_box(
        Vec3::new(-0.64, 0.64, 2.16),
        Vec3::new(0.20, 0.07, 0.04),
        MAT_EMISSIVE_CRIMSON,
        0.0,
        light_rear,
    );
    b.push_box(
        Vec3::new(0.64, 0.64, 2.16),
        Vec3::new(0.20, 0.07, 0.04),
        MAT_EMISSIVE_CRIMSON,
        0.0,
        light_rear,
    );

    // 4 wheels.
    for &(wx, wz) in &[(-0.88, -1.32), (0.88, -1.32), (-0.88, 1.32), (0.88, 1.32)] {
        b.push_cylinder_axis(
            Vec3::new(wx - 0.13, 0.34, wz),
            Vec3::new(wx + 0.13, 0.34, wz),
            0.34,
            0.34,
            12,
            MAT_DARK_GUNMETAL,
            0.25,
            tire,
        );
    }
    b.finish()
}

fn build_speedboat() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let hull = rgba_u8(242, 246, 250, 255);
    let stripe = rgba_u8(26, 178, 210, 255);
    let deck = rgba_u8(168, 124, 78, 255);
    let glass = rgba_u8(36, 62, 82, 255);

    // Main hull + tapered bow (-Z forward).
    b.push_box(
        Vec3::new(0.0, 0.15, 0.35),
        Vec3::new(1.05, 0.38, 2.0),
        MAT_VEHICLE_PAINT,
        0.60,
        hull,
    );
    b.push_box(
        Vec3::new(0.0, 0.22, -1.75),
        Vec3::new(0.62, 0.30, 0.95),
        MAT_VEHICLE_PAINT,
        0.60,
        hull,
    );
    b.push_box(
        Vec3::new(0.0, 0.28, -2.55),
        Vec3::new(0.26, 0.22, 0.45),
        MAT_VEHICLE_PAINT,
        0.60,
        stripe,
    );
    // Teak deck & windshield.
    b.push_box(
        Vec3::new(0.0, 0.56, 0.55),
        Vec3::new(0.86, 0.08, 1.45),
        MAT_TIMBER_DOCK,
        0.35,
        deck,
    );
    b.push_box(
        Vec3::new(0.0, 0.84, -0.35),
        Vec3::new(0.76, 0.24, 0.22),
        MAT_DARK_GUNMETAL,
        0.45,
        glass,
    );
    // Outboard motor.
    b.push_box(
        Vec3::new(0.0, 0.36, 2.48),
        Vec3::new(0.24, 0.42, 0.22),
        MAT_DARK_GUNMETAL,
        0.50,
        glass,
    );
    b.finish()
}

fn build_yacht() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let white = rgba_u8(248, 248, 246, 255);
    let navy = rgba_u8(28, 52, 88, 255);
    let teak = rgba_u8(176, 134, 86, 255);
    let cyan = rgba_u8(84, 224, 240, 255);

    b.push_box(
        Vec3::new(0.0, 0.45, 0.4),
        Vec3::new(2.15, 0.95, 5.2),
        MAT_VEHICLE_PAINT,
        0.50,
        white,
    );
    b.push_box(
        Vec3::new(0.0, 0.55, -5.2),
        Vec3::new(1.15, 0.78, 1.8),
        MAT_VEHICLE_PAINT,
        0.50,
        white,
    );
    b.push_box(
        Vec3::new(0.0, 1.48, 0.8),
        Vec3::new(1.85, 0.12, 4.2),
        MAT_TIMBER_DOCK,
        0.25,
        teak,
    );
    b.push_box(
        Vec3::new(0.0, 2.15, 0.6),
        Vec3::new(1.45, 0.65, 2.6),
        MAT_DARK_GUNMETAL,
        0.20,
        navy,
    );
    b.push_box(
        Vec3::new(0.0, 2.95, 0.8),
        Vec3::new(1.10, 0.32, 1.6),
        MAT_VEHICLE_PAINT,
        0.15,
        white,
    );
    b.push_box(
        Vec3::new(0.0, 1.35, -3.9),
        Vec3::new(0.42, 0.08, 0.25),
        MAT_EMISSIVE_CYAN,
        0.0,
        cyan,
    );
    b.finish()
}

fn build_surfboard() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let aqua = rgba_u8(42, 218, 226, 255);
    let stripe = rgba_u8(250, 246, 232, 255);
    let fin = rgba_u8(32, 36, 44, 255);

    b.push_ellipsoid(
        Vec3::new(0.0, 0.04, 0.0),
        Vec3::new(0.30, 0.045, 1.12),
        12,
        8,
        MAT_VEHICLE_PAINT,
        0.80,
        aqua,
    );
    b.push_box(
        Vec3::new(0.0, 0.085, 0.0),
        Vec3::new(0.05, 0.012, 0.92),
        MAT_VEHICLE_PAINT,
        0.75,
        stripe,
    );
    // Thruster tri-fin.
    b.push_box(
        Vec3::new(0.0, -0.08, 0.86),
        Vec3::new(0.015, 0.10, 0.11),
        MAT_DARK_GUNMETAL,
        0.90,
        fin,
    );
    b.push_box(
        Vec3::new(-0.14, -0.07, 0.74),
        Vec3::new(0.015, 0.08, 0.09),
        MAT_DARK_GUNMETAL,
        0.90,
        fin,
    );
    b.push_box(
        Vec3::new(0.14, -0.07, 0.74),
        Vec3::new(0.015, 0.08, 0.09),
        MAT_DARK_GUNMETAL,
        0.90,
        fin,
    );
    b.finish()
}

fn build_beach_npc() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let skin = rgba_u8(232, 192, 160, 255);
    let shirt = rgba_u8(242, 112, 76, 255);
    let shorts = rgba_u8(42, 134, 168, 255);
    let hair = rgba_u8(48, 36, 28, 255);

    // Legs.
    b.push_cylinder_axis(
        Vec3::new(-0.11, 0.0, 0.0),
        Vec3::new(-0.11, 0.82, 0.0),
        0.075,
        0.09,
        8,
        MAT_CHARACTER_SKIN,
        0.1,
        skin,
    );
    b.push_cylinder_axis(
        Vec3::new(0.11, 0.0, 0.0),
        Vec3::new(0.11, 0.82, 0.0),
        0.075,
        0.09,
        8,
        MAT_CHARACTER_SKIN,
        0.1,
        skin,
    );
    // Shorts + Torso.
    b.push_box(
        Vec3::new(0.0, 0.84, 0.0),
        Vec3::new(0.20, 0.16, 0.13),
        MAT_VEHICLE_PAINT,
        0.1,
        shorts,
    );
    b.push_box(
        Vec3::new(0.0, 1.22, 0.0),
        Vec3::new(0.22, 0.25, 0.13),
        MAT_VEHICLE_PAINT,
        0.1,
        shirt,
    );
    // Arms.
    b.push_cylinder_axis(
        Vec3::new(-0.27, 1.40, 0.0),
        Vec3::new(-0.31, 0.88, 0.04),
        0.06,
        0.05,
        8,
        MAT_CHARACTER_SKIN,
        0.1,
        skin,
    );
    b.push_cylinder_axis(
        Vec3::new(0.27, 1.40, 0.0),
        Vec3::new(0.31, 0.88, 0.04),
        0.06,
        0.05,
        8,
        MAT_CHARACTER_SKIN,
        0.1,
        skin,
    );
    // Head + hair cap.
    b.push_ellipsoid(
        Vec3::new(0.0, 1.62, 0.0),
        Vec3::new(0.125, 0.145, 0.13),
        10,
        8,
        MAT_CHARACTER_SKIN,
        0.1,
        skin,
    );
    b.push_ellipsoid(
        Vec3::new(0.0, 1.68, 0.02),
        Vec3::new(0.132, 0.10, 0.135),
        10,
        6,
        MAT_DARK_GUNMETAL,
        0.1,
        hair,
    );
    b.finish()
}

fn build_hammerhead_shark() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let grey = rgba_u8(116, 134, 152, 255);
    let belly = rgba_u8(210, 220, 228, 255);

    // Torpedo body (-Z forward).
    b.push_ellipsoid(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.36, 0.34, 1.65),
        12,
        8,
        MAT_DARK_GUNMETAL,
        0.95,
        grey,
    );
    b.push_ellipsoid(
        Vec3::new(0.0, -0.14, 0.0),
        Vec3::new(0.28, 0.18, 1.35),
        10,
        6,
        MAT_VEHICLE_PAINT,
        0.95,
        belly,
    );
    // Iconic cephalofoil hammer head.
    b.push_box(
        Vec3::new(0.0, 0.02, -1.52),
        Vec3::new(0.72, 0.08, 0.22),
        MAT_DARK_GUNMETAL,
        0.95,
        grey,
    );
    // Tall dorsal fin.
    b.push_box(
        Vec3::new(0.0, 0.56, -0.05),
        Vec3::new(0.04, 0.38, 0.28),
        MAT_DARK_GUNMETAL,
        0.95,
        grey,
    );
    // Pectoral fins.
    b.push_box(
        Vec3::new(-0.62, -0.10, -0.45),
        Vec3::new(0.45, 0.04, 0.24),
        MAT_DARK_GUNMETAL,
        0.95,
        grey,
    );
    b.push_box(
        Vec3::new(0.62, -0.10, -0.45),
        Vec3::new(0.45, 0.04, 0.24),
        MAT_DARK_GUNMETAL,
        0.95,
        grey,
    );
    // Tail crescent.
    b.push_box(
        Vec3::new(0.0, 0.26, 1.72),
        Vec3::new(0.04, 0.46, 0.20),
        MAT_DARK_GUNMETAL,
        0.95,
        grey,
    );
    b.finish()
}

fn build_spider_monster() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let chitin = rgba_u8(46, 36, 56, 255);
    let accent = rgba_u8(94, 42, 68, 255);
    let eye = rgba_u8(255, 42, 48, 255);

    // Cephalothorax + large armored abdomen.
    b.push_ellipsoid(
        Vec3::new(0.0, 0.72, -0.35),
        Vec3::new(0.46, 0.32, 0.52),
        10,
        8,
        MAT_SPIDER_CHITIN,
        0.45,
        chitin,
    );
    b.push_ellipsoid(
        Vec3::new(0.0, 0.92, 0.58),
        Vec3::new(0.66, 0.50, 0.76),
        12,
        8,
        MAT_SPIDER_CHITIN,
        0.50,
        accent,
    );

    // Crimson glowing eye cluster.
    for &(ex, ey) in &[(-0.18, 0.80), (-0.07, 0.84), (0.07, 0.84), (0.18, 0.80)] {
        b.push_ellipsoid(
            Vec3::new(ex, ey, -0.82),
            Vec3::new(0.055, 0.055, 0.055),
            6,
            4,
            MAT_EMISSIVE_CRIMSON,
            0.0,
            eye,
        );
    }

    // 8 articulated 2-segment arachnid legs (4 per side).
    let leg_z = [-0.62_f32, -0.26, 0.12, 0.48];
    for &side in &[-1.0_f32, 1.0_f32] {
        for (idx, &z0) in leg_z.iter().enumerate() {
            let spread = 1.0 + 0.15 * (idx as f32 - 1.5).abs();
            let hip = Vec3::new(side * 0.36, 0.68, z0);
            let knee = Vec3::new(side * 1.08 * spread, 1.24, z0 + (idx as f32 - 1.5) * 0.18);
            let foot = Vec3::new(side * 1.48 * spread, 0.0, z0 + (idx as f32 - 1.5) * 0.36);
            b.push_cylinder_axis(hip, knee, 0.065, 0.048, 6, MAT_SPIDER_CHITIN, 0.45, chitin);
            b.push_cylinder_axis(knee, foot, 0.048, 0.024, 6, MAT_SPIDER_CHITIN, 0.45, accent);
        }
    }
    b.finish()
}

fn build_weapon_rifle() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let gun = rgba_u8(62, 68, 78, 255);
    let rail = rgba_u8(94, 104, 118, 255);
    let optic_glow = rgba_u8(64, 240, 255, 255);

    // Receiver, barrel, stock, magazine, holo optic (-Z muzzle forward).
    b.push_box(
        Vec3::new(0.0, 0.02, 0.0),
        Vec3::new(0.045, 0.065, 0.24),
        MAT_DARK_GUNMETAL,
        0.1,
        gun,
    );
    b.push_cylinder_axis(
        Vec3::new(0.0, 0.03, -0.22),
        Vec3::new(0.0, 0.03, -0.58),
        0.022,
        0.018,
        8,
        MAT_DARK_GUNMETAL,
        0.1,
        rail,
    );
    b.push_box(
        Vec3::new(0.0, 0.00, 0.32),
        Vec3::new(0.038, 0.075, 0.14),
        MAT_DARK_GUNMETAL,
        0.1,
        gun,
    );
    b.push_box(
        Vec3::new(0.0, -0.10, -0.04),
        Vec3::new(0.028, 0.10, 0.045),
        MAT_DARK_GUNMETAL,
        0.1,
        rail,
    );
    b.push_box(
        Vec3::new(0.0, 0.11, -0.02),
        Vec3::new(0.030, 0.032, 0.075),
        MAT_EMISSIVE_CYAN,
        0.0,
        optic_glow,
    );
    b.finish()
}

fn build_wingsuit_player() -> (Vec<IslandVertex>, Vec<u32>) {
    let mut b = MeshBuilder::new();
    let suit = rgba_u8(236, 98, 42, 255);
    let wing = rgba_u8(36, 44, 58, 255);
    let visor = rgba_u8(78, 224, 244, 255);

    // Prone aerodynamic flyer (-Z forward, +Y up).
    b.push_ellipsoid(
        Vec3::new(0.0, 0.04, -0.78),
        Vec3::new(0.14, 0.13, 0.16),
        10,
        6,
        MAT_EMISSIVE_CYAN,
        0.2,
        visor,
    );
    b.push_box(
        Vec3::new(0.0, 0.0, -0.15),
        Vec3::new(0.24, 0.12, 0.52),
        MAT_VEHICLE_PAINT,
        0.1,
        suit,
    );
    // Swept arm-wing delta membranes.
    b.push_box(
        Vec3::new(-0.62, -0.02, 0.02),
        Vec3::new(0.48, 0.035, 0.42),
        MAT_DARK_GUNMETAL,
        0.1,
        wing,
    );
    b.push_box(
        Vec3::new(0.62, -0.02, 0.02),
        Vec3::new(0.48, 0.035, 0.42),
        MAT_DARK_GUNMETAL,
        0.1,
        wing,
    );
    // Leg-wing tail membrane.
    b.push_box(
        Vec3::new(0.0, -0.02, 0.58),
        Vec3::new(0.32, 0.04, 0.42),
        MAT_VEHICLE_PAINT,
        0.1,
        suit,
    );
    b.finish()
}

/// Build a `DynamicInstance` from a TRS transform, tint color, and material ID.
#[must_use]
pub fn make_instance(model: Mat4, color: Vec4, material_id: u32) -> super::types::DynamicInstance {
    let cols = model.to_cols_array_2d();
    super::types::DynamicInstance {
        model_col0: cols[0],
        model_col1: cols[1],
        model_col2: cols[2],
        model_col3: cols[3],
        color: color.to_array(),
        material_id,
        _pad: [0; 3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_bank_covers_every_prop_kind_with_valid_triangles() {
        let bank = PropMeshBank::procedural_only();
        assert_eq!(bank.meshes().len(), PropKind::ALL.len());
        for kind in PropKind::ALL {
            let (verts, indices) = bank.get(kind).expect("missing prop kind");
            assert!(!verts.is_empty(), "{kind:?} has no vertices");
            assert!(
                indices.len() >= 3 && indices.len() % 3 == 0,
                "{kind:?} has invalid indices"
            );
            for &idx in indices {
                assert!(
                    (idx as usize) < verts.len(),
                    "{kind:?} out-of-bounds index {idx}"
                );
            }
        }
    }

    #[test]
    fn load_with_fallbacks_never_panics_and_emits_report() {
        let bank = PropMeshBank::load_with_fallbacks();
        assert_eq!(bank.meshes().len(), PropKind::ALL.len());
        let report = bank.report();
        assert!(report.contains("Fernbank PropMeshBank"));
        for kind in PropKind::ALL {
            assert!(report.contains(kind.label()));
        }
    }

    #[test]
    fn recycled_car_keeps_every_face_or_rejects_over_budget_mesh() {
        let spec = prop_spec(PropKind::SportsCar);
        let pack = |triangles| {
            normalize_and_pack_mesh(
                vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                vec![Vec3::Z; 3],
                vec![Vec2::ZERO; 3],
                [0, 1, 2].repeat(triangles),
                &spec,
                Some(MAX_RECYCLED_CAR_TRIANGLES),
                None,
            )
        };
        let within = MAX_RECYCLED_TRIANGLES * 5;
        assert_eq!(pack(within).unwrap().1.len(), within * 3);
        assert!(pack(MAX_RECYCLED_CAR_TRIANGLES + 1).is_none());
    }
}
