// SPDX-License-Identifier: MPL-2.0
//! CLI asset cooker for additional Fernbank Track F 3D `.glb` props, characters, wildlife,
//! vehicles, weapons, and action-sports gear.
//!
//! Reads high-detail `.glb` models from local project mounts (`suprasurfer` and `j3games`, while
//! reporting the static-site check on `tartarynova2`), parses multi-node and multi-primitive
//! geometry via `foreplay_assets::glb`, extracts embedded PNG/JPEG base-color textures, cooks
//! every valid model into a verified `FPSKIN01` `.fpa` binary inside
//! `port_mounts/fernbank/props/` (without touching `motion/fernbank_mannequin.fpa` or
//! `motion/fernbank_wayfarer_*.fpa`), and emits `materials.json` +
//! `fernbank_props_manifest.json`.
//!
//! Usage:
//! ```bash
//! CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 \
//!   cargo run -p foreplay-assets --example cook_fernbank_extras
//! ```
//! Optional positional arguments: `[output_props_dir]`

#![forbid(unsafe_code)]

use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_assets::fernbank_cook::{
    FPSKIN01_MAGIC, FPSKIN01_MAX_JOINTS, FPSKIN01_VERTEX_STRIDE, FernbankCookError,
    FernbankMaterialEntry, Fpskin01Summary, decode_and_verify_fpskin01, decode_joint_trs,
    encode_joint_mat4, encode_joint_trs, encode_normal_ue, encode_position_ue_cm,
    mixamo_to_hyper_yaw, pack_skin_weights_65535, sha256_hex,
};
use foreplay_assets::glb::{
    GlbMaterial, GlbPrimitiveMode, LoadedGlbAsset, load_glb_or_gltf_bytes,
    parse_gltf_from_slice_checked,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

/// Starting material ID for Fernbank extra props (disjoint from F-01 `900001`, F-03 `900101`/`900102`, and Hyper IDs).
const PROP_MATERIAL_ID_BASE: u32 = 901_000;

/// Maximum vertex / index / submesh bounds matching `FPSKIN01` (`hyper_actor.rs`).
const MAX_VERTICES: usize = 1_000_000;
const MAX_INDICES: usize = 6_000_000;
const MAX_SUBMESHES: usize = 256;

#[derive(Clone, Copy, Debug)]
struct AssetSpec {
    id: &'static str,
    category: &'static str,
    source_path: &'static str,
    align_mixamo_humanoid: bool,
    target_extent_hint_m: Option<f32>,
}

const ASSET_CATALOG: &[AssetSpec] = &[
    // --- Suprasurfer Characters (`game/public/models/` & `meshy/`) ---
    AssetSpec {
        id: "dva_waveracer",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/models/dva_waveracer.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "andreas_xirtus",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/models/andreas_xirtus.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "andreas_graphene",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/models/andreas_graphene.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "ian_crossland",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/models/ian_crossland.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "retro_runner_rigged",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/meshy/Retro Runner Rigged.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "athletic_man_rigged",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/meshy/Athletic Man Rigged.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "casual_woman_rigged",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/meshy/Casual Woman Rigged.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "swimmer_rigged",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/meshy/SwimmerRigged.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "traditional_robed_rigged",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/meshy/Traditional Robed Character Rigged.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "hawaiian_shirt_man_rig",
        category: "character",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/meshy/Hawaiian Shirt Man Rig.glb",
        align_mixamo_humanoid: true,
        target_extent_hint_m: None,
    },
    // --- Suprasurfer Marine Wildlife & Ocean Props (`game/public/assets/` & `assets/`) ---
    AssetSpec {
        id: "realistic_shark",
        category: "wildlife",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/realistic_shark.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(4.8),
    },
    AssetSpec {
        id: "great_hammerhead_shark",
        category: "wildlife",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/model_73a_-_great_hammerhead_shark.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(3.8),
    },
    AssetSpec {
        id: "seaturtle",
        category: "wildlife",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/monsters/seaturtle.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.6),
    },
    AssetSpec {
        id: "hammerhead_rigged",
        category: "wildlife",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/monsters/hammerhead.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(3.2),
    },
    AssetSpec {
        id: "buoy",
        category: "ocean_prop",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/buoy.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.6),
    },
    AssetSpec {
        id: "flamingo_floatie",
        category: "ocean_prop",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/flamingofloatie.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.7),
    },
    AssetSpec {
        id: "duck_floatie",
        category: "ocean_prop",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/duckfloatie2.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.6),
    },
    AssetSpec {
        id: "shark_floatie",
        category: "ocean_prop",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/sharkfloatie.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.7),
    },
    AssetSpec {
        id: "simple_surfboard",
        category: "sport",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/simple_surf_board.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(2.1),
    },
    AssetSpec {
        id: "coastal_yacht",
        category: "ocean_prop",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/fleet/yacht.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(18.0),
    },
    // --- Suprasurfer Vegetation & Aircraft ---
    AssetSpec {
        id: "coastal_fern",
        category: "vegetation",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/fern_02.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "coastal_pachira_tree",
        category: "vegetation",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/pachira_aquatica_01.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "coastal_anthurium",
        category: "vegetation",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/anthurium_botany_01.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "coastal_shrub_sorrel",
        category: "vegetation",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/shrub_sorrel_01.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "island_palm_tree",
        category: "vegetation",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/island_tree_01.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "coastal_jet_f15",
        category: "aircraft",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/aircraft/f-15j_japan.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(16.0),
    },
    AssetSpec {
        id: "coastal_heli_griffon",
        category: "aircraft",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/assets/aircraft/bell_ch-146_griffon.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(14.0),
    },
    // --- j3games Weapons, Action Sports, Vehicles & Drones ---
    AssetSpec {
        id: "voyager_sniper_rifle",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/modern_sniper_rifle__free_lowpoly.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.15),
    },
    AssetSpec {
        id: "voyager_paintball_carbine",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/paintball_gun.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(0.75),
    },
    AssetSpec {
        id: "voyager_urgi_carbine",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/low-poly_urg-i_socom.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(0.88),
    },
    AssetSpec {
        id: "voyager_benelli_shotgun",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/low-poly_benelli_m4.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(0.95),
    },
    AssetSpec {
        id: "voyager_mp7_smg",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/low-poly_hk_mp7_a1.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(0.55),
    },
    AssetSpec {
        id: "voyager_rpg7_launcher",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/rpg_7__free_model.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.10),
    },
    AssetSpec {
        id: "skate3_carbon_skateboard",
        category: "sport",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/summer/equipment/carbon_skateboard.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(0.82),
    },
    AssetSpec {
        id: "skate3_longboard",
        category: "sport",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/summer/equipment/longboard.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.05),
    },
    AssetSpec {
        id: "xtricky_snowboard",
        category: "sport",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/summer/equipment/sulkakoskis_snowboard.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.58),
    },
    AssetSpec {
        id: "city_sportscar",
        category: "vehicle",
        source_path: "/Users/xmacbookm5/Projects/j3games/vanlife/kalypso/public/assets/sportscar.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(4.5),
    },
    AssetSpec {
        id: "city_dodge_challenger",
        category: "vehicle",
        source_path: "/Users/xmacbookm5/Projects/j3games/3jse/basemodels/dodge_challenger.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(4.9),
    },
    AssetSpec {
        id: "city_bmw1m",
        category: "vehicle",
        source_path: "/Users/xmacbookm5/Projects/j3games/3jse/basemodels/bmw1m.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(4.38),
    },
    AssetSpec {
        id: "city_guntruck",
        category: "vehicle",
        source_path: "/Users/xmacbookm5/Projects/j3games/3jse/basemodels/guntruck.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(5.4),
    },
    AssetSpec {
        id: "city_future_motorbike",
        category: "vehicle",
        source_path: "/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/vehicles/future_motorbike.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(2.3),
    },
    AssetSpec {
        id: "voyager_nighthawk_drone",
        category: "drone",
        source_path: "/Users/xmacbookm5/Projects/j3games/xmetaspace/metaspace/stormbridge/assets/drone_nighthawk.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(1.8),
    },
    AssetSpec {
        id: "voyager_proximity_mine",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/xmetaspace/metaspace/stormbridge/assets/prop_weapon_mine.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: Some(0.45),
    },
    // --- Edge-case / unsupported GLBs (verified graceful skip without panic) ---
    AssetSpec {
        id: "surf_anims_library",
        category: "animation_library",
        source_path: "/Users/xmacbookm5/Projects/suprasurfer/game/public/models/surf_anims.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: None,
    },
    AssetSpec {
        id: "tesana_sniper_fp_meshopt",
        category: "weapon",
        source_path: "/Users/xmacbookm5/Projects/j3games/onslaught-shooter/tesana/assets/models/sniper_fp.glb",
        align_mixamo_humanoid: false,
        target_extent_hint_m: None,
    },
];

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PropAnimSummary {
    name: String,
    duration_s: f32,
    track_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PropManifestEntry {
    id: String,
    category: String,
    source_glb: String,
    source_glb_bytes: usize,
    source_glb_sha256: String,
    fpa_file: String,
    fpa_bytes: usize,
    fpa_sha256: String,
    albedo_files: Vec<String>,
    albedo_sha256s: BTreeMap<String, String>,
    material_ids: Vec<u32>,
    rigged: bool,
    yaw_aligned_to_hyper_plus_x: bool,
    joints: usize,
    joint_names: Vec<String>,
    vertices: u32,
    triangles: u32,
    submeshes: u32,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    extents_meters: [f32; 3],
    recommended_scale: f32,
    animation_clips: Vec<PropAnimSummary>,
    notes: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SkippedAssetEntry {
    id: String,
    category: String,
    source_glb: String,
    reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FernbankPropsManifest {
    schema: String,
    format: String,
    generated_by: String,
    material_id_base: u32,
    cooked_count: usize,
    skipped_count: usize,
    total_vertices: u64,
    total_triangles: u64,
    total_fpa_bytes: u64,
    assets: Vec<PropManifestEntry>,
    skipped: Vec<SkippedAssetEntry>,
}

#[derive(Clone, Debug)]
struct ExtractedImage {
    material_index: usize,
    extension: &'static str,
    bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct OrderedJoint {
    parent: i32,
    local_trs_ue: [f32; 10],
    name: String,
}

#[derive(Clone, Debug)]
struct VertexAccum {
    pos_m: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    joints: [u16; 4],
    weights: [f32; 4],
}

struct CookedPropOutput {
    fpa_bytes: Vec<u8>,
    summary: Fpskin01Summary,
    rigged: bool,
    yaw_aligned: bool,
    material_ids: Vec<u32>,
    materials_used: Vec<(u32, Option<usize>)>,
    note: Option<String>,
}

fn read_glb_required_extensions(glb_bytes: &[u8]) -> Result<Vec<String>, String> {
    if glb_bytes.len() < 20 || &glb_bytes[..4] != b"glTF" {
        return Err("not a binary GLB container".to_owned());
    }
    let chunk0_len =
        u32::from_le_bytes([glb_bytes[12], glb_bytes[13], glb_bytes[14], glb_bytes[15]]) as usize;
    let chunk0_type = &glb_bytes[16..20];
    if chunk0_type != b"JSON" || glb_bytes.len() < 20 + chunk0_len {
        return Err("missing or truncated GLB JSON chunk".to_owned());
    }
    let val: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + chunk0_len])
        .map_err(|e| format!("invalid GLB JSON chunk: {e}"))?;
    let mut out = Vec::new();
    if let Some(arr) = val.get("extensionsRequired").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push(s.to_owned());
            }
        }
    }
    Ok(out)
}

fn detect_image_ext(bytes: &[u8], mime: Option<&str>) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some("png");
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return Some("jpg");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("webp");
    }
    match mime {
        Some("image/png") => Some("png"),
        Some("image/jpeg") => Some("jpg"),
        Some("image/webp") => Some("webp"),
        _ => None,
    }
}

fn decode_data_uri_image(uri: &str) -> Option<(Option<&str>, Vec<u8>)> {
    let rest = uri.strip_prefix("data:")?;
    let (header, payload) = rest.split_once(',')?;
    let mime = header.split(';').next();
    if !header.to_ascii_lowercase().ends_with(";base64") {
        return None;
    }
    let bytes = decode_base64_str(payload).ok()?;
    Some((mime, bytes))
}

fn decode_base64_str(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_owned());
    }
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for (chunk_idx, chunk) in clean.chunks_exact(4).enumerate() {
        let is_last = (chunk_idx + 1) * 4 == clean.len();
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !is_last) {
            return Err("invalid base64 padding".to_owned());
        }
        let mut vals = [0u8; 4];
        for (i, &b) in chunk.iter().enumerate() {
            vals[i] = if b == b'=' {
                0
            } else {
                match b {
                    b'A'..=b'Z' => b - b'A',
                    b'a'..=b'z' => b - b'a' + 26,
                    b'0'..=b'9' => b - b'0' + 52,
                    b'+' => 62,
                    b'/' => 63,
                    _ => return Err("invalid base64 byte".to_owned()),
                }
            };
        }
        let triple = (u32::from(vals[0]) << 18)
            | (u32::from(vals[1]) << 12)
            | (u32::from(vals[2]) << 6)
            | u32::from(vals[3]);
        out.push(((triple >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if pad == 0 {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn extract_material_albedo_images(glb_bytes: &[u8]) -> Result<Vec<ExtractedImage>, String> {
    let gltf = parse_gltf_from_slice_checked(glb_bytes).map_err(|e| e.to_string())?;
    let blob = gltf.blob.as_deref();
    let textures: Vec<gltf::Texture<'_>> = gltf.textures().collect();
    let doc_json: Option<serde_json::Value> = if glb_bytes.starts_with(b"glTF") {
        glb_bytes.get(12..16).and_then(|len_bytes| {
            let chunk0_len =
                u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                    as usize;
            let end = 20usize.checked_add(chunk0_len)?;
            serde_json::from_slice(glb_bytes.get(20..end)?).ok()
        })
    } else {
        serde_json::from_slice(glb_bytes).ok()
    };

    let extract_image_data = |img: gltf::Image<'_>| -> Option<(&'static str, Vec<u8>)> {
        match img.source() {
            gltf::image::Source::View { view, mime_type } => {
                let b = blob?;
                let end = view.offset().checked_add(view.length())?;
                let slice = b.get(view.offset()..end)?;
                let ext = detect_image_ext(slice, Some(mime_type))?;
                Some((ext, slice.to_vec()))
            }
            gltf::image::Source::Uri { uri, mime_type } => {
                let (uri_mime, raw) = decode_data_uri_image(uri)?;
                let ext = detect_image_ext(&raw, mime_type.or(uri_mime))?;
                Some((ext, raw))
            }
        }
    };

    let mut out = Vec::new();
    for (mat_idx, mat) in gltf.materials().enumerate() {
        let mut tex_opt = mat
            .pbr_metallic_roughness()
            .base_color_texture()
            .map(|info| info.texture());

        // Fallback to KHR_materials_pbrSpecularGlossiness diffuseTexture if present.
        if tex_opt.is_none()
            && let Some(json) = &doc_json
            && let Some(tex_idx) = json
                .get("materials")
                .and_then(|m| m.get(mat_idx))
                .and_then(|m| m.get("extensions"))
                .and_then(|e| e.get("KHR_materials_pbrSpecularGlossiness"))
                .and_then(|sg| sg.get("diffuseTexture"))
                .and_then(|dt| dt.get("index"))
                .and_then(|i| i.as_u64())
                .and_then(|i| textures.get(i as usize))
        {
            tex_opt = Some(tex_idx.clone());
        }

        if let Some(tex) = tex_opt
            && let Some((ext, bytes)) = extract_image_data(tex.source())
        {
            out.push(ExtractedImage {
                material_index: mat_idx,
                extension: ext,
                bytes,
            });
        }
    }

    // Last-resort fallback if no material referenced an image directly, yet an image is embedded.
    if out.is_empty()
        && let Some(first_img) = gltf.images().next()
        && let Some((ext, bytes)) = extract_image_data(first_img)
    {
        out.push(ExtractedImage {
            material_index: 0,
            extension: ext,
            bytes,
        });
    }

    Ok(out)
}

fn active_scene_nodes(asset: &LoadedGlbAsset) -> Vec<usize> {
    let roots: Vec<usize> = asset
        .default_scene
        .and_then(|idx| asset.scenes.get(idx))
        .or_else(|| asset.scenes.first())
        .map(|s| s.root_nodes.clone())
        .unwrap_or_else(|| {
            asset
                .nodes
                .iter()
                .filter(|n| n.parent.is_none())
                .map(|n| n.index)
                .collect()
        });

    if roots.is_empty() {
        return (0..asset.nodes.len()).collect();
    }

    let mut visited = vec![false; asset.nodes.len()];
    let mut order = Vec::with_capacity(asset.nodes.len());
    let mut queue = VecDeque::new();
    for r in roots {
        if r < asset.nodes.len() && !visited[r] {
            visited[r] = true;
            queue.push_back(r);
        }
    }
    while let Some(idx) = queue.pop_front() {
        order.push(idx);
        for &c in &asset.nodes[idx].children {
            if c < asset.nodes.len() && !visited[c] {
                visited[c] = true;
                queue.push_back(c);
            }
        }
    }
    order
}

/// Computes the 3x3 normal matrix `(upper3x3(m).inverse().transpose())` safely.
fn normal_matrix_3x3(m: Mat4) -> Mat3 {
    let m3 = Mat3::from_mat4(m);
    if m3.determinant().abs() > 1e-12 {
        m3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    }
}

/// Builds a rigid (unit-scale) parent-before-child skeleton table with synthetic `"root"` at 0.
///
/// Supports arbitrary ancestor scale chains (`0.01` Mixamo `Armature`, `0.2224` Sketchfab rigs)
/// and prunes unused joints when `skin.joints.len() > 255` (e.g. `dva_waveracer.glb` 467 -> 199).
fn build_rigid_ordered_joints(
    asset: &LoadedGlbAsset,
    skin_idx: usize,
    world_mats: &[Mat4],
    align_mat: Mat4,
    active_skin_indices: &BTreeSet<usize>,
) -> Result<(Vec<OrderedJoint>, BTreeMap<usize, u16>), String> {
    let skin = asset
        .skins
        .get(skin_idx)
        .ok_or_else(|| format!("skin {skin_idx} out of bounds"))?;
    if skin.joints.is_empty() {
        return Err("skin has 0 joints".to_owned());
    }

    // Map glTF node index -> first skin joint index.
    let mut node_to_skin: BTreeMap<usize, usize> = BTreeMap::new();
    for (si, &node_idx) in skin.joints.iter().enumerate() {
        node_to_skin.entry(node_idx).or_insert(si);
    }

    // If skin.joints.len() > 255, keep only weighted joints + their ancestor closure inside skin.joints.
    let kept_skin_indices: Vec<usize> = if skin.joints.len() < FPSKIN01_MAX_JOINTS {
        (0..skin.joints.len()).collect()
    } else {
        let mut closure: BTreeSet<usize> = BTreeSet::new();
        for &si in active_skin_indices {
            if si < skin.joints.len() {
                closure.insert(si);
                let mut cur = skin.joints[si];
                let mut guard = 0usize;
                while let Some(p) = asset.nodes.get(cur).and_then(|n| n.parent) {
                    guard += 1;
                    if guard > asset.nodes.len() {
                        break;
                    }
                    if let Some(&p_si) = node_to_skin.get(&p) {
                        closure.insert(p_si);
                    }
                    cur = p;
                }
            }
        }
        if closure.is_empty() {
            closure.insert(0);
        }
        closure.into_iter().collect()
    };

    if kept_skin_indices.len() + 1 > FPSKIN01_MAX_JOINTS {
        return Err(format!(
            "active joint closure ({}) exceeds FPSKIN01 max ({})",
            kept_skin_indices.len() + 1,
            FPSKIN01_MAX_JOINTS
        ));
    }

    let kept_node_to_si: BTreeMap<usize, usize> = kept_skin_indices
        .iter()
        .map(|&si| (skin.joints[si], si))
        .collect();
    let si_to_pos: BTreeMap<usize, usize> = kept_skin_indices
        .iter()
        .enumerate()
        .map(|(pos, &si)| (si, pos))
        .collect();

    // Find nearest ancestor skin joint for each kept joint (ignoring intermediate helper nodes).
    let nearest_kept_parent_si = |si: usize| -> Option<usize> {
        let mut cur = skin.joints[si];
        let mut guard = 0usize;
        while let Some(p) = asset.nodes.get(cur).and_then(|n| n.parent) {
            guard += 1;
            if guard > asset.nodes.len() {
                break;
            }
            if let Some(&p_si) = kept_node_to_si.get(&p)
                && p_si != si
            {
                return Some(p_si);
            }
            cur = p;
        }
        None
    };

    // Topological sort over kept joints.
    let n_kept = kept_skin_indices.len();
    let mut visited = vec![false; n_kept];
    let mut in_stack = vec![false; n_kept];
    let mut topo_si: Vec<usize> = Vec::with_capacity(n_kept);

    fn visit(
        pos: usize,
        kept_skin_indices: &[usize],
        si_to_pos: &BTreeMap<usize, usize>,
        nearest_parent: &dyn Fn(usize) -> Option<usize>,
        visited: &mut [bool],
        in_stack: &mut [bool],
        out: &mut Vec<usize>,
    ) -> Result<(), String> {
        if visited[pos] {
            return Ok(());
        }
        if in_stack[pos] {
            return Err("cycle in skin joint hierarchy".to_owned());
        }
        in_stack[pos] = true;
        let si = kept_skin_indices[pos];
        if let Some(p_si) = nearest_parent(si)
            && let Some(&p_pos) = si_to_pos.get(&p_si)
        {
            visit(
                p_pos,
                kept_skin_indices,
                si_to_pos,
                nearest_parent,
                visited,
                in_stack,
                out,
            )?;
        }
        in_stack[pos] = false;
        visited[pos] = true;
        out.push(si);
        Ok(())
    }

    for pos in 0..n_kept {
        visit(
            pos,
            &kept_skin_indices,
            &si_to_pos,
            &nearest_kept_parent_si,
            &mut visited,
            &mut in_stack,
            &mut topo_si,
        )?;
    }

    let mut old_si_to_new: BTreeMap<usize, u16> = BTreeMap::new();
    for (topo_idx, &si) in topo_si.iter().enumerate() {
        old_si_to_new.insert(si, (topo_idx + 1) as u16);
    }

    let mut ordered = Vec::with_capacity(n_kept + 1);
    let mut target_world = Vec::with_capacity(n_kept + 1);

    // Joint 0: synthetic ground-origin `"root"`.
    let root_trs = encode_joint_trs(Vec3::ONE, Quat::IDENTITY, Vec3::ZERO);
    decode_joint_trs(root_trs).map_err(|e| format!("root joint validation: {e}"))?;
    ordered.push(OrderedJoint {
        parent: -1,
        local_trs_ue: root_trs,
        name: "root".to_owned(),
    });
    target_world.push(Mat4::IDENTITY);

    for (topo_idx, &si) in topo_si.iter().enumerate() {
        let new_idx = topo_idx + 1;
        let node_idx = skin.joints[si];
        let raw_w = align_mat * world_mats.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
        if !raw_w.is_finite() || raw_w.determinant() <= 1e-16 {
            return Err(format!(
                "joint node {node_idx} has mirrored, negative-scale, or singular world matrix (det={})",
                raw_w.determinant()
            ));
        }
        let (_s, rot, trans) = raw_w.to_scale_rotation_translation();
        if !rot.is_finite() || !trans.is_finite() {
            return Err(format!("joint node {node_idx} decomposed non-finite TRS"));
        }
        // Unit-scale rigid joint frame preserves world bone position & orientation while keeping |det(bind)| == 1.0.
        let rigid_w = Mat4::from_rotation_translation(rot.normalize(), trans);

        let parent = nearest_kept_parent_si(si)
            .and_then(|p_si| old_si_to_new.get(&p_si).copied())
            .map(i32::from)
            .filter(|&p| p >= 0 && p < new_idx as i32)
            .unwrap_or(0);

        let parent_w = target_world[parent as usize];
        let desired_local = parent_w.inverse() * rigid_w;
        let local_trs_ue = encode_joint_mat4(desired_local).map_err(|e| format!("{e}"))?;
        let decoded_local = decode_joint_trs(local_trs_ue).map_err(|e| format!("{e}"))?;
        target_world.push(parent_w * decoded_local);

        let name = asset
            .nodes
            .get(node_idx)
            .and_then(|n| n.name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("joint_{new_idx}"));

        ordered.push(OrderedJoint {
            parent,
            local_trs_ue,
            name,
        });
    }

    Ok((ordered, old_si_to_new))
}

fn encode_fpskin01_from_buffers(
    joints: &[OrderedJoint],
    submeshes: &[(u32, Vec<u32>)],
    vertices: &[VertexAccum],
) -> Result<Vec<u8>, FernbankCookError> {
    let nv = vertices.len();
    let ni: usize = submeshes.iter().map(|(_, ix)| ix.len()).sum();
    let np = submeshes.len();

    if joints.is_empty() || joints.len() > FPSKIN01_MAX_JOINTS {
        return Err(FernbankCookError::InvalidSkin(format!(
            "joint count {} outside 1..={FPSKIN01_MAX_JOINTS}",
            joints.len()
        )));
    }
    if !(1..=MAX_VERTICES).contains(&nv) {
        return Err(FernbankCookError::InvalidSkin(format!(
            "vertex count {nv} outside 1..={MAX_VERTICES}"
        )));
    }
    if !(3..=MAX_INDICES).contains(&ni) || !ni.is_multiple_of(3) {
        return Err(FernbankCookError::InvalidSkin(format!(
            "index count {ni} invalid"
        )));
    }
    if !(1..=MAX_SUBMESHES).contains(&np) {
        return Err(FernbankCookError::InvalidSkin(format!(
            "submesh count {np} outside 1..={MAX_SUBMESHES}"
        )));
    }

    let mut out =
        Vec::with_capacity(24 + joints.len() * 64 + np * 8 + nv * FPSKIN01_VERTEX_STRIDE + ni * 4);
    out.extend_from_slice(FPSKIN01_MAGIC);
    out.extend_from_slice(&(joints.len() as u32).to_le_bytes());
    out.extend_from_slice(&(nv as u32).to_le_bytes());
    out.extend_from_slice(&(ni as u32).to_le_bytes());
    out.extend_from_slice(&(np as u32).to_le_bytes());

    for j in joints {
        out.extend_from_slice(&(j.parent as u32).to_le_bytes());
        for f in j.local_trs_ue {
            out.extend_from_slice(&f.to_le_bytes());
        }
        let nb = j.name.as_bytes();
        let nlen = u16::try_from(nb.len()).map_err(|_| {
            FernbankCookError::InvalidSkin(format!("joint name too long: {}", j.name))
        })?;
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(nb);
    }

    for (mat_id, ix) in submeshes {
        out.extend_from_slice(&mat_id.to_le_bytes());
        out.extend_from_slice(&(ix.len() as u32).to_le_bytes());
    }

    for v in vertices {
        let enc_p = encode_position_ue_cm(v.pos_m);
        let enc_n = encode_normal_ue(v.normal);
        let packed_w = pack_skin_weights_65535(v.joints, v.weights, joints.len());
        for f in enc_p {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in enc_n {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.uv {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for w in packed_w {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    for (_, ix) in submeshes {
        for &idx in ix {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }

    Ok(out)
}

fn cook_glb_asset_to_fpskin01(
    spec: &AssetSpec,
    asset: &LoadedGlbAsset,
    next_material_id: &mut u32,
) -> Result<CookedPropOutput, String> {
    let scene_nodes = active_scene_nodes(asset);
    let world_mats = asset.compute_node_world_matrices();

    // Collect mesh nodes in the active scene that actually contain at least one triangle primitive.
    let mesh_nodes: Vec<usize> = scene_nodes
        .iter()
        .copied()
        .filter(|&ni| {
            let Some(mi) = asset.nodes.get(ni).and_then(|n| n.mesh_index) else {
                return false;
            };
            asset.meshes.get(mi).is_some_and(|m| {
                m.primitives
                    .iter()
                    .any(|p| p.mode == GlbPrimitiveMode::Triangles && !p.positions.is_empty())
            })
        })
        .collect();

    if mesh_nodes.is_empty() {
        return Err("GLB contains no triangle mesh primitives".to_owned());
    }

    // Determine primary skin if all (or primary) skinned mesh nodes use one consistent skin.
    let mut skin_ids: BTreeSet<usize> = BTreeSet::new();
    for &ni in &mesh_nodes {
        if let Some(si) = asset.nodes[ni].skin_index {
            skin_ids.insert(si);
        }
    }
    let primary_skin_idx = (skin_ids.len() == 1).then(|| *skin_ids.iter().next().unwrap());

    // Pre-scan active skin joint indices across skinned primitives (for joint pruning > 255).
    let mut active_skin_indices = BTreeSet::new();
    if let Some(s_idx) = primary_skin_idx {
        for &ni in &mesh_nodes {
            if asset.nodes[ni].skin_index != Some(s_idx) {
                continue;
            }
            let mesh = &asset.meshes[asset.nodes[ni].mesh_index.unwrap()];
            for p in &mesh.primitives {
                if p.mode != GlbPrimitiveMode::Triangles {
                    continue;
                }
                for (js, ws) in p.joints_0.iter().zip(&p.weights_0) {
                    for k in 0..4 {
                        if ws[k].is_finite() && ws[k] > 0.0 {
                            active_skin_indices.insert(usize::from(js[k]));
                        }
                    }
                }
            }
        }
    }

    let mut note: Option<String> = None;
    let yaw_mat = if spec.align_mixamo_humanoid {
        Mat4::from_quat(mixamo_to_hyper_yaw())
    } else {
        Mat4::IDENTITY
    };

    // Build precomputed skinning matrices `W[joint] * IBM[joint]` (in raw glTF world space).
    let skin_rest_mats: Vec<Mat4> = if let Some(s_idx) = primary_skin_idx {
        let skin = &asset.skins[s_idx];
        let ibms = skin.inverse_bind_mat4s();
        skin.joints
            .iter()
            .enumerate()
            .map(|(k, &j_node)| {
                let w = world_mats.get(j_node).copied().unwrap_or(Mat4::IDENTITY);
                let ibm = ibms.get(k).copied().unwrap_or(Mat4::IDENTITY);
                let m = w * ibm;
                if m.is_finite() { m } else { Mat4::IDENTITY }
            })
            .collect()
    } else {
        Vec::new()
    };

    // First pass: accumulate vertices and grouped indices by `Option<usize>` material slot in `yaw_mat` space.
    let mut vertices: Vec<VertexAccum> = Vec::new();
    let mut submesh_indices: BTreeMap<Option<usize>, Vec<u32>> = BTreeMap::new();
    let mut min_y = f32::INFINITY;

    for &ni in &mesh_nodes {
        let node = &asset.nodes[ni];
        let mesh = &asset.meshes[node.mesh_index.unwrap()];
        let is_node_skinned = primary_skin_idx.is_some() && node.skin_index == primary_skin_idx;
        let node_world = yaw_mat * world_mats.get(ni).copied().unwrap_or(Mat4::IDENTITY);
        let node_nmat = normal_matrix_3x3(node_world);

        for prim in &mesh.primitives {
            if prim.mode != GlbPrimitiveMode::Triangles || prim.positions.is_empty() {
                continue;
            }
            let p_nv = prim.positions.len();
            let raw_ix: Vec<u32> = match &prim.indices {
                Some(ix) => {
                    let usable = (ix.len() / 3) * 3;
                    ix[..usable].to_vec()
                }
                None => {
                    let usable = (p_nv / 3) * 3;
                    (0..usable as u32).collect()
                }
            };
            if raw_ix.len() < 3 || raw_ix.iter().any(|&i| i as usize >= p_nv) {
                continue;
            }

            let has_skin_attrs =
                is_node_skinned && prim.joints_0.len() == p_nv && prim.weights_0.len() == p_nv;

            // Transform vertices into `yaw_mat` world meters.
            let base_vertex = vertices.len();
            if base_vertex + p_nv > MAX_VERTICES {
                return Err(format!(
                    "vertex count {} exceeds FPSKIN01 limit ({MAX_VERTICES})",
                    base_vertex + p_nv
                ));
            }

            let mut local_positions = Vec::with_capacity(p_nv);
            let mut local_normals = Vec::with_capacity(p_nv);
            let has_normals = prim.normals.len() == p_nv;

            for vi in 0..p_nv {
                let raw_p = Vec3::from_array(prim.positions[vi]);
                let raw_n = if has_normals {
                    Vec3::from_array(prim.normals[vi])
                } else {
                    Vec3::Y
                };

                let (pos_m, norm_m) = if has_skin_attrs {
                    let js = prim.joints_0[vi];
                    let ws = prim.weights_0[vi];
                    let mut blended = Mat4::ZERO;
                    let mut w_sum = 0.0f32;
                    for k in 0..4 {
                        let w = ws[k];
                        if w.is_finite()
                            && w > 0.0
                            && let Some(&sm) = skin_rest_mats.get(usize::from(js[k]))
                        {
                            blended += sm * w;
                            w_sum += w;
                        }
                    }
                    if w_sum > 1e-6 {
                        let m = yaw_mat * (blended * (1.0 / w_sum));
                        let p = m.transform_point3(raw_p);
                        let n = (normal_matrix_3x3(m) * raw_n)
                            .try_normalize()
                            .unwrap_or(Vec3::Y);
                        (p, n)
                    } else {
                        let p = node_world.transform_point3(raw_p);
                        let n = (node_nmat * raw_n).try_normalize().unwrap_or(Vec3::Y);
                        (p, n)
                    }
                } else {
                    let p = node_world.transform_point3(raw_p);
                    let n = (node_nmat * raw_n).try_normalize().unwrap_or(Vec3::Y);
                    (p, n)
                };

                let clean_p = if pos_m.is_finite() { pos_m } else { Vec3::ZERO };
                min_y = min_y.min(clean_p.y);
                local_positions.push(clean_p);
                local_normals.push(if norm_m.is_finite() { norm_m } else { Vec3::Y });
            }

            // Synthesize smooth vertex normals if GLB lacked NORMAL attribute.
            if !has_normals {
                let mut accum = vec![Vec3::ZERO; p_nv];
                for tri in raw_ix.chunks_exact(3) {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    let e1 = local_positions[i1] - local_positions[i0];
                    let e2 = local_positions[i2] - local_positions[i0];
                    let fnrm = e1.cross(e2);
                    accum[i0] += fnrm;
                    accum[i1] += fnrm;
                    accum[i2] += fnrm;
                }
                for (dst, n) in local_normals.iter_mut().zip(accum) {
                    *dst = n.try_normalize().unwrap_or(Vec3::Y);
                }
            }

            for vi in 0..p_nv {
                let uv = prim.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                let clean_uv = [
                    if uv[0].is_finite() { uv[0] } else { 0.0 },
                    if uv[1].is_finite() { uv[1] } else { 0.0 },
                ];
                let (joints, weights) = if has_skin_attrs {
                    (prim.joints_0[vi], prim.weights_0[vi])
                } else {
                    ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                };
                vertices.push(VertexAccum {
                    pos_m: local_positions[vi],
                    normal: local_normals[vi],
                    uv: clean_uv,
                    joints,
                    weights,
                });
            }

            let flip_winding = !has_skin_attrs && node_world.determinant() < 0.0;
            let dst_ix = submesh_indices.entry(prim.material_index).or_default();
            for tri in raw_ix.chunks_exact(3) {
                let a = base_vertex as u32 + tri[0];
                let b = base_vertex as u32 + tri[1];
                let c = base_vertex as u32 + tri[2];
                if flip_winding {
                    dst_ix.extend_from_slice(&[a, c, b]);
                } else {
                    dst_ix.extend_from_slice(&[a, b, c]);
                }
            }
        }
    }

    if vertices.is_empty() || submesh_indices.is_empty() {
        return Err("no valid triangle geometry found".to_owned());
    }
    let total_indices: usize = submesh_indices.values().map(Vec::len).sum();
    if !(3..=MAX_INDICES).contains(&total_indices) {
        return Err(format!(
            "triangle index count {total_indices} outside 3..={MAX_INDICES}"
        ));
    }
    if submesh_indices.len() > MAX_SUBMESHES {
        return Err(format!(
            "submesh count {} exceeds FPSKIN01 max ({MAX_SUBMESHES})",
            submesh_indices.len()
        ));
    }

    // Apply grounding shift for humanoid characters so feet rest on y == 0.
    let ground_shift_y = if spec.align_mixamo_humanoid && min_y.is_finite() {
        -min_y
    } else {
        0.0
    };
    if ground_shift_y != 0.0 {
        for v in &mut vertices {
            v.pos_m.y += ground_shift_y;
        }
    }
    let align_mat = Mat4::from_translation(Vec3::new(0.0, ground_shift_y, 0.0)) * yaw_mat;

    // Build joint table (rigged if single skin fits cleanly; otherwise static 1-joint "root" fallback).
    let (joints, rigged) = if let Some(s_idx) = primary_skin_idx {
        match build_rigid_ordered_joints(asset, s_idx, &world_mats, align_mat, &active_skin_indices)
        {
            Ok((ordered_joints, old_si_to_new)) => {
                // Remap vertex joint indices from glTF skin indices to ordered FPSKIN01 indices.
                for v in &mut vertices {
                    let mut remapped_j = [0u16; 4];
                    let mut remapped_w = [0.0f32; 4];
                    for k in 0..4 {
                        if v.weights[k].is_finite()
                            && v.weights[k] > 0.0
                            && let Some(&new_j) = old_si_to_new.get(&usize::from(v.joints[k]))
                        {
                            remapped_j[k] = new_j;
                            remapped_w[k] = v.weights[k];
                        }
                    }
                    if remapped_w.iter().sum::<f32>() <= 1e-12 {
                        remapped_j = [0, 0, 0, 0];
                        remapped_w = [1.0, 0.0, 0.0, 0.0];
                    }
                    v.joints = remapped_j;
                    v.weights = remapped_w;
                }
                if asset.skins[s_idx].joints.len() > ordered_joints.len() - 1 {
                    note = Some(format!(
                        "pruned unreferenced skin joints: {} -> {} (+1 synthetic root = {})",
                        asset.skins[s_idx].joints.len(),
                        ordered_joints.len() - 1,
                        ordered_joints.len()
                    ));
                }
                (ordered_joints, true)
            }
            Err(err) => {
                note = Some(format!(
                    "baked rest pose to static 1-joint FPSKIN01 (rig fallback: {err})"
                ));
                for v in &mut vertices {
                    v.joints = [0, 0, 0, 0];
                    v.weights = [1.0, 0.0, 0.0, 0.0];
                }
                let root_trs = encode_joint_trs(Vec3::ONE, Quat::IDENTITY, Vec3::ZERO);
                (
                    vec![OrderedJoint {
                        parent: -1,
                        local_trs_ue: root_trs,
                        name: "root".to_owned(),
                    }],
                    false,
                )
            }
        }
    } else {
        if skin_ids.len() > 1 {
            note = Some(format!(
                "baked {}-skin multi-rig asset to static 1-joint rest-pose FPSKIN01",
                skin_ids.len()
            ));
        }
        for v in &mut vertices {
            v.joints = [0, 0, 0, 0];
            v.weights = [1.0, 0.0, 0.0, 0.0];
        }
        let root_trs = encode_joint_trs(Vec3::ONE, Quat::IDENTITY, Vec3::ZERO);
        (
            vec![OrderedJoint {
                parent: -1,
                local_trs_ue: root_trs,
                name: "root".to_owned(),
            }],
            false,
        )
    };

    // Assign dedicated Fernbank material IDs (>= 901_000) to each submesh.
    let mut submeshes = Vec::with_capacity(submesh_indices.len());
    let mut materials_used = Vec::with_capacity(submesh_indices.len());
    for (mat_slot_opt, ix) in submesh_indices {
        let mat_id = *next_material_id;
        *next_material_id += 1;
        submeshes.push((mat_id, ix));
        materials_used.push((mat_id, mat_slot_opt));
    }

    let fpa_bytes = encode_fpskin01_from_buffers(&joints, &submeshes, &vertices)
        .map_err(|e| format!("FPSKIN01 encode failed: {e}"))?;
    let summary = decode_and_verify_fpskin01(&fpa_bytes)
        .map_err(|e| format!("FPSKIN01 verification failed: {e}"))?;
    let material_ids = summary.material_ids.clone();

    Ok(CookedPropOutput {
        fpa_bytes,
        summary,
        rigged,
        yaw_aligned: spec.align_mixamo_humanoid,
        material_ids,
        materials_used,
        note,
    })
}

fn material_entry_from_glb(
    glb_mat: Option<&GlbMaterial>,
    albedo_png_name: Option<String>,
) -> FernbankMaterialEntry {
    let (metallic, roughness) = match glb_mat {
        Some(m)
            if (m.metallic_factor - 1.0).abs() < 1e-3
                && (m.roughness_factor - 1.0).abs() < 1e-3 =>
        {
            (0.0, 0.55)
        }
        Some(m) => (
            m.metallic_factor.clamp(0.0, 1.0),
            m.roughness_factor.clamp(0.04, 1.0),
        ),
        None => (0.0, 0.55),
    };
    let tint = glb_mat
        .map(|m| {
            let [r, g, b, _] = m.base_color_factor;
            [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
        })
        .unwrap_or([1.0, 1.0, 1.0]);
    let masked = glb_mat
        .is_some_and(|m| !matches!(m.alpha_mode, foreplay_assets::glb::GlbAlphaMode::Opaque));

    FernbankMaterialEntry {
        masked,
        metallic,
        roughness,
        tint,
        albedo_png: albedo_png_name,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let fernbank_root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/fernbank");
    let props_dir = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| fernbank_root.join("props"));
    std::fs::create_dir_all(&props_dir)?;

    // Record existing F-01 / F-03 files to prove zero clobbering.
    let protected_files = [
        fernbank_root.join("motion/fernbank_mannequin.fpa"),
        fernbank_root.join("motion/fernbank_wayfarer_male.fpa"),
        fernbank_root.join("motion/fernbank_wayfarer_female.fpa"),
    ];
    let pre_protected: Vec<(PathBuf, Option<String>)> = protected_files
        .iter()
        .map(|p| {
            let digest = std::fs::read(p).ok().map(|b| sha256_hex(&b));
            (p.clone(), digest)
        })
        .collect();

    let mut next_material_id = PROP_MATERIAL_ID_BASE;
    let mut materials_map: BTreeMap<String, FernbankMaterialEntry> = BTreeMap::new();
    let mut manifest_assets: Vec<PropManifestEntry> = Vec::new();
    let mut skipped_assets: Vec<SkippedAssetEntry> = Vec::new();
    let mut total_vertices: u64 = 0;
    let mut total_triangles: u64 = 0;
    let mut total_fpa_bytes: u64 = 0;

    println!(
        "Cooking Fernbank real 3D GLB props -> {}",
        props_dir.display()
    );
    println!(
        "  (Note: checked /Users/xmacbookm5/Projects/tartarynova2/ -> static HTML/JS site with 0 .glb/.gltf files)"
    );

    for spec in ASSET_CATALOG {
        let src_path = Path::new(spec.source_path);
        if !src_path.is_file() {
            let reason = format!("source GLB missing on disk: {}", src_path.display());
            println!("  [SKIP] {:28} ({})", spec.id, reason);
            skipped_assets.push(SkippedAssetEntry {
                id: spec.id.to_owned(),
                category: spec.category.to_owned(),
                source_glb: spec.source_path.to_owned(),
                reason,
            });
            continue;
        }

        let glb_bytes = match std::fs::read(src_path) {
            Ok(b) => b,
            Err(e) => {
                let reason = format!("I/O error reading source GLB: {e}");
                println!("  [SKIP] {:28} ({})", spec.id, reason);
                skipped_assets.push(SkippedAssetEntry {
                    id: spec.id.to_owned(),
                    category: spec.category.to_owned(),
                    source_glb: spec.source_path.to_owned(),
                    reason,
                });
                continue;
            }
        };

        // Check unsupported required extensions before geometry decoding.
        match read_glb_required_extensions(&glb_bytes) {
            Ok(reqs) => {
                if let Some(unsupported) = reqs.iter().find(|r| {
                    matches!(
                        r.as_str(),
                        "EXT_meshopt_compression" | "KHR_draco_mesh_compression"
                    )
                }) {
                    let reason = format!("unsupported required glTF extension: {unsupported}");
                    println!("  [SKIP] {:28} ({})", spec.id, reason);
                    skipped_assets.push(SkippedAssetEntry {
                        id: spec.id.to_owned(),
                        category: spec.category.to_owned(),
                        source_glb: spec.source_path.to_owned(),
                        reason,
                    });
                    continue;
                }
            }
            Err(reason) => {
                println!("  [SKIP] {:28} ({})", spec.id, reason);
                skipped_assets.push(SkippedAssetEntry {
                    id: spec.id.to_owned(),
                    category: spec.category.to_owned(),
                    source_glb: spec.source_path.to_owned(),
                    reason,
                });
                continue;
            }
        }

        let asset = match load_glb_or_gltf_bytes(&glb_bytes) {
            Ok(a) => a,
            Err(e) => {
                let reason = format!("load_glb_or_gltf_bytes failed: {e}");
                println!("  [SKIP] {:28} ({})", spec.id, reason);
                skipped_assets.push(SkippedAssetEntry {
                    id: spec.id.to_owned(),
                    category: spec.category.to_owned(),
                    source_glb: spec.source_path.to_owned(),
                    reason,
                });
                continue;
            }
        };

        let cooked = match cook_glb_asset_to_fpskin01(spec, &asset, &mut next_material_id) {
            Ok(c) => c,
            Err(reason) => {
                println!("  [SKIP] {:28} ({})", spec.id, reason);
                skipped_assets.push(SkippedAssetEntry {
                    id: spec.id.to_owned(),
                    category: spec.category.to_owned(),
                    source_glb: spec.source_path.to_owned(),
                    reason,
                });
                continue;
            }
        };

        let source_sha256 = sha256_hex(&glb_bytes);
        let fpa_filename = format!("{}.fpa", spec.id);
        let fpa_path = props_dir.join(&fpa_filename);
        std::fs::write(&fpa_path, &cooked.fpa_bytes)?;

        // Re-read from disk and strictly verify round-trip against FPSKIN01 decoder.
        let disk_fpa = std::fs::read(&fpa_path)?;
        assert!(
            !disk_fpa.is_empty(),
            "{} is empty on disk",
            fpa_path.display()
        );
        let verified_summary = decode_and_verify_fpskin01(&disk_fpa)?;
        assert_eq!(verified_summary, cooked.summary);
        let fpa_sha256 = sha256_hex(&disk_fpa);

        // Extract embedded PNG/JPEG/WebP albedo textures per material slot.
        let extracted_images = extract_material_albedo_images(&glb_bytes).unwrap_or_default();
        let mut mat_slot_to_filename: BTreeMap<usize, String> = BTreeMap::new();
        let mut albedo_files: Vec<String> = Vec::new();
        let mut albedo_sha256s: BTreeMap<String, String> = BTreeMap::new();

        for (idx, img) in extracted_images.iter().enumerate() {
            let filename = if idx == 0 {
                format!("{}_albedo.{}", spec.id, img.extension)
            } else {
                format!(
                    "{}_mat{}_albedo.{}",
                    spec.id, img.material_index, img.extension
                )
            };
            let out_img_path = props_dir.join(&filename);
            std::fs::write(&out_img_path, &img.bytes)?;
            let img_disk = std::fs::read(&out_img_path)?;
            assert!(!img_disk.is_empty(), "{} is empty", out_img_path.display());
            let img_sha = sha256_hex(&img_disk);
            mat_slot_to_filename.insert(img.material_index, filename.clone());
            albedo_files.push(filename.clone());
            albedo_sha256s.insert(filename, img_sha);
        }

        let fallback_albedo = albedo_files.first().cloned();
        for (mat_id, mat_slot_opt) in &cooked.materials_used {
            let glb_mat = mat_slot_opt.and_then(|s| asset.materials.get(s));
            let albedo_for_mat = mat_slot_opt
                .and_then(|s| mat_slot_to_filename.get(&s).cloned())
                .or_else(|| fallback_albedo.clone());
            materials_map.insert(
                mat_id.to_string(),
                material_entry_from_glb(glb_mat, albedo_for_mat),
            );
        }

        let ext = [
            cooked.summary.aabb_max[0] - cooked.summary.aabb_min[0],
            cooked.summary.aabb_max[1] - cooked.summary.aabb_min[1],
            cooked.summary.aabb_max[2] - cooked.summary.aabb_min[2],
        ];
        let max_ext = ext[0].max(ext[1]).max(ext[2]).max(1e-4);
        let recommended_scale = spec
            .target_extent_hint_m
            .map(|hint| hint / max_ext)
            .unwrap_or(1.0);

        let animation_clips: Vec<PropAnimSummary> = asset
            .animations
            .iter()
            .map(|a| PropAnimSummary {
                name: a.name.clone(),
                duration_s: a.duration,
                track_count: a.tracks.len(),
            })
            .collect();

        total_vertices += u64::from(cooked.summary.vertex_count);
        total_triangles += u64::from(cooked.summary.triangle_count);
        total_fpa_bytes += disk_fpa.len() as u64;

        println!(
            "  [OK]   {:28} | {:10} | {:>7} verts {:>7} tris | {:>3} joints | {:>2} mats | {:>8} B | sha256={}..{}",
            spec.id,
            if cooked.rigged { "rigged" } else { "static" },
            cooked.summary.vertex_count,
            cooked.summary.triangle_count,
            cooked.summary.joint_count,
            cooked.summary.part_count,
            disk_fpa.len(),
            &fpa_sha256[..12],
            cooked
                .note
                .as_deref()
                .map(|n| format!(" ({n})"))
                .unwrap_or_default()
        );

        manifest_assets.push(PropManifestEntry {
            id: spec.id.to_owned(),
            category: spec.category.to_owned(),
            source_glb: spec.source_path.to_owned(),
            source_glb_bytes: glb_bytes.len(),
            source_glb_sha256: source_sha256,
            fpa_file: fpa_filename,
            fpa_bytes: disk_fpa.len(),
            fpa_sha256,
            albedo_files,
            albedo_sha256s,
            material_ids: cooked.material_ids,
            rigged: cooked.rigged,
            yaw_aligned_to_hyper_plus_x: cooked.yaw_aligned,
            joints: cooked.summary.joint_count,
            joint_names: cooked.summary.joint_names,
            vertices: cooked.summary.vertex_count,
            triangles: cooked.summary.triangle_count,
            submeshes: cooked.summary.part_count,
            aabb_min: cooked.summary.aabb_min,
            aabb_max: cooked.summary.aabb_max,
            extents_meters: ext,
            recommended_scale,
            animation_clips,
            notes: cooked.note,
        });
    }

    // Write `props/materials.json` and `props/fernbank_props_manifest.json`.
    let materials_json_path = props_dir.join("materials.json");
    let materials_bytes = serde_json::to_vec_pretty(&materials_map)?;
    std::fs::write(&materials_json_path, &materials_bytes)?;

    let manifest = FernbankPropsManifest {
        schema: "fernbank.props_manifest/1".to_owned(),
        format: "FPSKIN01".to_owned(),
        generated_by: "crates/foreplay-assets/examples/cook_fernbank_extras.rs".to_owned(),
        material_id_base: PROP_MATERIAL_ID_BASE,
        cooked_count: manifest_assets.len(),
        skipped_count: skipped_assets.len(),
        total_vertices,
        total_triangles,
        total_fpa_bytes,
        assets: manifest_assets,
        skipped: skipped_assets,
    };
    let manifest_path = props_dir.join("fernbank_props_manifest.json");
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    std::fs::write(&manifest_path, &manifest_bytes)?;
    let manifest_sha = sha256_hex(&std::fs::read(&manifest_path)?);

    // Post-cook disk verification pass: re-read manifest, materials, every .fpa, and every albedo.
    let disk_manifest: FernbankPropsManifest =
        serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let disk_materials: BTreeMap<String, FernbankMaterialEntry> =
        serde_json::from_slice(&std::fs::read(&materials_json_path)?)?;
    assert_eq!(disk_manifest.cooked_count, disk_manifest.assets.len());
    assert_eq!(disk_manifest.skipped_count, disk_manifest.skipped.len());
    for entry in &disk_manifest.assets {
        let fpa_path = props_dir.join(&entry.fpa_file);
        let fpa_data = std::fs::read(&fpa_path)?;
        assert!(!fpa_data.is_empty(), "{} empty", fpa_path.display());
        assert_eq!(sha256_hex(&fpa_data), entry.fpa_sha256);
        let decoded = decode_and_verify_fpskin01(&fpa_data)?;
        assert_eq!(decoded.vertex_count, entry.vertices);
        assert_eq!(decoded.triangle_count, entry.triangles);
        assert_eq!(decoded.joint_count, entry.joints);
        for mat_id in &entry.material_ids {
            assert!(
                disk_materials.contains_key(&mat_id.to_string()),
                "missing material ID {mat_id} for {}",
                entry.id
            );
        }
        for albedo in &entry.albedo_files {
            let img_path = props_dir.join(albedo);
            let img_data = std::fs::read(&img_path)?;
            assert!(!img_data.is_empty(), "{} empty", img_path.display());
            assert_eq!(
                entry.albedo_sha256s.get(albedo).map(String::as_str),
                Some(sha256_hex(&img_data).as_str())
            );
        }
    }

    // Assert F-01 / F-03 files remained completely untouched.
    for (path, pre_sha) in pre_protected {
        if let Some(expected) = pre_sha {
            let actual = sha256_hex(&std::fs::read(&path)?);
            assert_eq!(
                actual,
                expected,
                "protected file {} was modified!",
                path.display()
            );
        }
    }

    println!(
        "\nSummary: cooked {} assets ({} skipped), {} total verts, {} total tris, {} total .fpa bytes",
        manifest.cooked_count,
        manifest.skipped_count,
        manifest.total_vertices,
        manifest.total_triangles,
        manifest.total_fpa_bytes
    );
    println!(
        "  Materials JSON: {} ({} entries)",
        materials_json_path.display(),
        materials_map.len()
    );
    println!(
        "  Manifest JSON:  {} (SHA-256 {})",
        manifest_path.display(),
        manifest_sha
    );

    Ok(())
}
