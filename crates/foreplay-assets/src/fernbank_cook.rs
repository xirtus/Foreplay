// SPDX-License-Identifier: MPL-2.0
//! Fernbank Asset Cooker (`F-01` NPC Wooden Mannequin -> `FPSKIN01` `.fpa`, materials, and
//! `fernbank_overrides.json` manifest).
//!
//! Converts a Mixamo-rigged `.glb` character asset into the native `FPSKIN01` binary skin
//! format consumed by `foreplay-player::hyper_actor`, extracts its embedded PNG albedo
//! texture into a dedicated Fernbank material ID (never reusing Hyper `MI_Manny_*`/`MI_Quinn_*`),
//! and emits `2855.json`–`2858.json` body descriptors plus `fernbank_overrides.json`.

use crate::glb::{
    GlbAnimationClip, GlbAnimationProperty, GlbInterpolation, GlbLoadError, GlbPrimitiveMode,
    GlbTrackValues, LoadedGlbAsset, load_glb_or_gltf_bytes, parse_gltf_from_slice_checked,
};
use bevy_math::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Binary magic header for `FPSKIN01` (64-byte vertex stride, 8 packed influences).
pub const FPSKIN01_MAGIC: &[u8; 8] = b"FPSKIN01";

/// Binary magic header for `FPMOUNT1` `.fpclip` motion index files.
pub const FPMOUNT1_MAGIC: &[u8; 8] = b"FPMOUNT1";

/// Binary magic header for `FPPOSE01` native cooked `.fp` motion packets.
pub const FPPOSE01_MAGIC: &[u8; 8] = b"FPPOSE01";

/// Uniform sample rate (ticks/sec) used for cooked Fernbank resident clips.
pub const FERNBANK_CLIP_FPS: u32 = 30;

/// Rigid Y-axis yaw alignment (`+90°`) from Mixamo/glTF character space (`+Z` forward, `+X` left,
/// `+Y` up) into Hyper `SKM_Manny` / `hyper_actor.rs` actor space (`+X` forward, `-Z` left,
/// `+Z` right, `+Y` up).
pub const MIXAMO_TO_HYPER_YAW_RAD: f32 = std::f32::consts::FRAC_PI_2;

/// Returns the rigid yaw quaternion aligning Mixamo `+Z`-forward characters to Hyper `+X`-forward.
#[must_use]
pub fn mixamo_to_hyper_yaw() -> Quat {
    Quat::from_rotation_y(MIXAMO_TO_HYPER_YAW_RAD)
}

/// All pose roles required by `foreplay-player::hyper_residents` across `2855.json`–`2858.json`.
pub const FERNBANK_RESIDENT_POSE_ROLES: [&str; 14] = [
    "walk",
    "run",
    "break_0",
    "break_1",
    "montage_1017",
    "single_2113",
    "single_2555",
    "single_2556",
    "single_2557",
    "single_2558",
    "single_2559",
    "single_2560",
    "single_2563",
    "single_2564",
];

/// Vertex stride in bytes for `FPSKIN01` (`3*f32 pos + 3*f32 norm + 2*f32 uv + 8*u32 influences`).
pub const FPSKIN01_VERTEX_STRIDE: usize = 64;

/// Maximum joint palette size supported by `hyper_actor.rs`.
pub const FPSKIN01_MAX_JOINTS: usize = 256;

/// Dedicated Fernbank material ID for the F-01 wooden mannequin (disjoint from Hyper IDs).
pub const FERNBANK_MANNEQUIN_MATERIAL_ID: u32 = 900_001;

/// Resident body IDs overridden by the F-01 Fernbank NPC mannequin.
pub const FERNBANK_RESIDENT_BODY_IDS: [&str; 4] = ["2855", "2856", "2857", "2858"];

/// Expected SHA-256 of the local Meshy wooden mannequin GLB.
pub const EXPECTED_MESHY_MANNEQUIN_SHA256: &str =
    "bff0e92fc7d5906404668135420333f68fef30294dd212a108408165c642f8fe";

/// Default filename for the cooked Fernbank mannequin `.fpa` inside `motion/`.
pub const DEFAULT_MANNEQUIN_FPA_NAME: &str = "fernbank_mannequin.fpa";

/// Default filename for the extracted embedded PNG albedo inside `materials/`.
pub const DEFAULT_MANNEQUIN_ALBEDO_PNG: &str = "900001_albedo.png";

/// Errors produced while cooking or verifying Fernbank mannequin assets.
#[derive(Debug, Error)]
pub enum FernbankCookError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("input GLB SHA-256 mismatch: expected {expected}, got {actual}")]
    Sha256Mismatch { expected: String, actual: String },
    #[error("GLB parse error: {0}")]
    Glb(#[from] GlbLoadError),
    #[error("raw glTF container parse error: {0}")]
    RawGltf(#[from] gltf::Error),
    #[error("missing required GLB data: {0}")]
    MissingData(String),
    #[error("invalid skin or joint transform: {0}")]
    InvalidSkin(String),
    #[error("invalid FPSKIN01 binary: {0}")]
    InvalidFpskin01(String),
    #[error("invalid motion clip binary: {0}")]
    InvalidClip(String),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Configuration for cooking a Fernbank mannequin GLB into a local mount directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FernbankCookConfig {
    /// Expected lowercase hex SHA-256 of the input GLB, if strict verification is desired.
    pub expected_sha256: Option<String>,
    /// Dedicated Fernbank material ID to emit in `materials/materials.json` and `.fpa` submeshes.
    pub material_id: u32,
    /// Resident body IDs to map in `fernbank_overrides.json` and emit `<id>.json` for.
    pub body_ids: Vec<String>,
    /// Filename of the cooked `.fpa` inside `<out_dir>/motion/`.
    pub fpa_filename: String,
}

impl Default for FernbankCookConfig {
    fn default() -> Self {
        Self {
            expected_sha256: Some(EXPECTED_MESHY_MANNEQUIN_SHA256.to_owned()),
            material_id: FERNBANK_MANNEQUIN_MATERIAL_ID,
            body_ids: FERNBANK_RESIDENT_BODY_IDS
                .iter()
                .map(|id| (*id).to_owned())
                .collect(),
            fpa_filename: DEFAULT_MANNEQUIN_FPA_NAME.to_owned(),
        }
    }
}

/// Override manifest schema matching `foreplay_player::asset_profile::OverrideManifest`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FernbankOverrideManifest {
    #[serde(default)]
    pub bodies: BTreeMap<String, FernbankBodyOverride>,
    #[serde(default)]
    pub clips: BTreeMap<String, String>,
}

/// Per-body override entry matching `foreplay_player::asset_profile::BodyOverride`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FernbankBodyOverride {
    pub fpa: String,
    pub json: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub materials_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Material entry written to `materials/materials.json` (compatible with `hyper_geometry::Material`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FernbankMaterialEntry {
    pub masked: bool,
    pub metallic: f32,
    pub roughness: f32,
    pub tint: [f32; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub albedo_png: Option<String>,
}

/// Metadata for a cooked Fernbank animation clip written into `<body_id>.json` (`clips` / `poses`).
///
/// Matches the JSON fields expected by `foreplay-player::hyper_actor::mounted_pose` (`index`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CookedClipMetadata {
    pub name: String,
    pub index: String,
    pub duration: f64,
    pub joints: usize,
    pub layout: String,
    pub root_motion: bool,
    pub track_count: usize,
}

/// Per-body descriptor written to `motion/<body_id>.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FernbankBodyDescriptor {
    pub asset_id: String,
    pub body_id: String,
    pub rig_dialect: String,
    pub source_glb_sha256: String,
    pub fpa_sha256: String,
    pub joints: usize,
    pub joint_names: Vec<String>,
    pub vertices: u32,
    pub triangles: u32,
    pub materials: Vec<u32>,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub height_meters: f32,
    pub clips: Vec<CookedClipMetadata>,
    pub poses: BTreeMap<String, CookedClipMetadata>,
}

/// Verification summary returned by [`decode_and_verify_fpmount1`].
#[derive(Clone, Debug, PartialEq)]
pub struct Fpmount1Summary {
    pub joint_count: usize,
    pub joint_names: Vec<String>,
    pub parents: Vec<i32>,
    pub duration: f64,
}

/// Verification summary returned by [`decode_and_verify_fppose01`].
#[derive(Clone, Debug, PartialEq)]
pub struct Fppose01Summary {
    pub joint_count: usize,
    pub joint_names: Vec<String>,
    pub parents: Vec<i32>,
    pub duration: f64,
    pub track_count: usize,
}

/// Verification summary returned by [`decode_and_verify_fpskin01`].
#[derive(Clone, Debug, PartialEq)]
pub struct Fpskin01Summary {
    pub joint_count: usize,
    pub joint_names: Vec<String>,
    pub vertex_count: u32,
    pub index_count: u32,
    pub triangle_count: u32,
    pub part_count: u32,
    pub material_ids: Vec<u32>,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub height_meters: f32,
    pub min_bind_det_abs: f32,
}

/// Report returned after cooking a Fernbank mannequin GLB to disk.
#[derive(Clone, Debug, PartialEq)]
pub struct FernbankCookReport {
    pub input_glb_bytes: usize,
    pub input_glb_sha256: String,
    pub fpa_path: PathBuf,
    pub fpa_bytes: usize,
    pub fpa_sha256: String,
    pub albedo_png_path: Option<PathBuf>,
    pub albedo_png_bytes: usize,
    pub materials_json_path: PathBuf,
    pub manifest_path: PathBuf,
    pub body_json_paths: Vec<PathBuf>,
    pub fpclip_paths: Vec<PathBuf>,
    pub native_fp_paths: Vec<PathBuf>,
    pub clips: Vec<CookedClipMetadata>,
    pub summary: Fpskin01Summary,
}

/// Internal joint record after topological ordering.
#[derive(Clone, Debug)]
struct OrderedJoint {
    node_index: usize,
    parent: i32,
    local_trs_ue: [f32; 10],
    rest_scale: Vec3,
    rest_rot: Quat,
    rest_trans: Vec3,
    name: String,
}

/// Ancestor transform above the root skin joint (e.g. Mixamo `Armature` 0.01 cm->m scale).
#[derive(Clone, Copy, Debug)]
struct AncestorTransform {
    scale: Vec3,
    rot: Quat,
    trans: Vec3,
}

/// One cooked joint channel at uniform `fps` ticks.
#[derive(Clone, Debug)]
enum CookedTrack {
    Translation {
        joint: usize,
        keys: Vec<(u32, Vec3)>,
    },
    Rotation {
        joint: usize,
        keys: Vec<(u32, Quat)>,
    },
    Scale {
        joint: usize,
        keys: Vec<(u32, Vec3)>,
    },
}

/// Complete cooked clip ready for `FPMOUNT1` `.fpclip` + `FPPOSE01` `.fpclip.fp` serialization.
#[derive(Clone, Debug)]
struct CookedClip {
    role: String,
    index_filename: String,
    duration: f64,
    fps: u32,
    tracks: Vec<CookedTrack>,
}

/// Precomputed Slice-by-8 IEEE 802.3 CRC-32 lookup tables (8 KiB, L1-resident).
const CRC32_SLICE8: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut x = i as u32;
        let mut b = 0;
        while b < 8 {
            x = (x >> 1) ^ if x & 1 == 1 { 0xedb8_8320 } else { 0 };
            b += 1;
        }
        t[0][i] = x;
        i += 1;
    }
    let mut s = 1usize;
    while s < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        s += 1;
    }
    t
};

/// Computes standard IEEE 802.3 CRC-32 via Slice-by-8 (matching `foreplay-core::mounted_motion::crc32`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut acc = !0_u32;
    let chunks = bytes.chunks_exact(8);
    let tail = chunks.remainder();
    for c in chunks {
        let lo = acc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        acc = CRC32_SLICE8[7][(lo & 0xff) as usize]
            ^ CRC32_SLICE8[6][((lo >> 8) & 0xff) as usize]
            ^ CRC32_SLICE8[5][((lo >> 16) & 0xff) as usize]
            ^ CRC32_SLICE8[4][(lo >> 24) as usize]
            ^ CRC32_SLICE8[3][(hi & 0xff) as usize]
            ^ CRC32_SLICE8[2][((hi >> 8) & 0xff) as usize]
            ^ CRC32_SLICE8[1][((hi >> 16) & 0xff) as usize]
            ^ CRC32_SLICE8[0][(hi >> 24) as usize];
    }
    for &b in tail {
        acc = (acc >> 8) ^ CRC32_SLICE8[0][((acc as u8) ^ b) as usize];
    }
    !acc
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

#[inline(always)]
fn sha256_compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, dst) in w[..16].iter_mut().enumerate() {
        let o = i * 4;
        *dst = u32::from_be_bytes([chunk[o], chunk[o + 1], chunk[o + 2], chunk[o + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

/// Computes the FIPS 180-4 SHA-256 digest of `data` using zero-allocation streaming pure safe Rust.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let chunks = data.chunks_exact(64);
    let rem = chunks.remainder();
    for chunk in chunks {
        let block: &[u8; 64] = chunk.try_into().expect("chunks_exact(64)");
        sha256_compress(&mut h, block);
    }

    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    let first: &[u8; 64] = tail[..64].try_into().expect("64-byte tail block");
    sha256_compress(&mut h, first);
    if tail_len == 128 {
        let second: &[u8; 64] = tail[64..128].try_into().expect("64-byte tail block");
        sha256_compress(&mut h, second);
    }

    let mut out = [0u8; 32];
    for (dst, word) in out.chunks_exact_mut(4).zip(h) {
        dst.copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Computes lowercase hexadecimal SHA-256 digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Encodes a Y-up meter position into the UE cm/Z-up vertex space expected by `hyper_actor.rs`'s
/// WGSL shader (`vec3f(p.y, p.z, -p.x) * 0.01`).
#[must_use]
pub fn encode_position_ue_cm(pos_m: Vec3) -> [f32; 3] {
    [-pos_m.z * 100.0, pos_m.x * 100.0, pos_m.y * 100.0]
}

/// Decodes a UE cm/Z-up vertex position back to Y-up meters (exact mirror of `hyper_actor.rs`).
#[must_use]
pub fn decode_position_ue_cm(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[1], p[2], -p[0]) * 0.01
}

/// Encodes a Y-up unit normal into UE Z-up space (`vec3f(n.y, n.z, -n.x)`).
#[must_use]
pub fn encode_normal_ue(n: Vec3) -> [f32; 3] {
    let unit = n.try_normalize().unwrap_or(Vec3::Y);
    [-unit.z, unit.x, unit.y]
}

/// Decodes a UE Z-up normal back to Y-up space.
#[must_use]
pub fn decode_normal_ue(n: [f32; 3]) -> Vec3 {
    Vec3::new(n[1], n[2], -n[0])
}

fn normalize_quat_or_identity(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Encodes a Y-up meter joint TRS into the 10-float UE cm/Z-up payload decoded by
/// `hyper_actor.rs::joint`.
#[must_use]
pub fn encode_joint_trs(scale: Vec3, rotation: Quat, translation_m: Vec3) -> [f32; 10] {
    let q = normalize_quat_or_identity(rotation);
    [
        q.z,
        -q.x,
        -q.y,
        q.w,
        -translation_m.z * 100.0,
        translation_m.x * 100.0,
        translation_m.y * 100.0,
        scale.z,
        scale.x,
        scale.y,
    ]
}

/// Encodes a finite invertible Y-up meter `Mat4` into the 10-float joint payload.
pub fn encode_joint_mat4(m: Mat4) -> Result<[f32; 10], FernbankCookError> {
    if !m.is_finite() || m.determinant().abs() < 1e-7 {
        return Err(FernbankCookError::InvalidSkin(
            "joint matrix is non-finite or singular".into(),
        ));
    }
    let (scale, rotation, translation) = m.to_scale_rotation_translation();
    Ok(encode_joint_trs(scale, rotation, translation))
}

/// Decodes a 10-float `FPSKIN01` joint payload using the exact math and invariants of
/// `hyper_actor.rs::joint`.
pub fn decode_joint_trs(t: [f32; 10]) -> Result<Mat4, FernbankCookError> {
    let rot = Quat::from_xyzw(-t[1], -t[2], t[0], t[3]);
    if !rot.is_normalized() {
        return Err(FernbankCookError::InvalidFpskin01(
            "joint rotation quaternion is not normalized".into(),
        ));
    }
    let local = Mat4::from_scale_rotation_translation(
        Vec3::new(t[8], t[9], t[7]),
        rot,
        Vec3::new(t[5], t[6], -t[4]) * 0.01,
    );
    if !local.is_finite() || local.determinant().abs() < 1e-7 {
        return Err(FernbankCookError::InvalidFpskin01(
            "decoded joint local bind is non-finite or singular".into(),
        ));
    }
    Ok(local)
}

/// Quantizes 4 skinning weights into 4 `(joint_index << 16) | weight_u16` words (padded to 8 words
/// for `FPSKIN01`) such that the `u16` weights sum to **exact `65535`** (`hyper_actor.rs`
/// invariant) and every joint index is `< joint_count`.
#[must_use]
pub fn pack_skin_weights_65535(
    joints: [u16; 4],
    weights: [f32; 4],
    joint_count: usize,
) -> [u32; 8] {
    let mut clean_w = [0.0f64; 4];
    let mut clean_j = [0u16; 4];
    let mut sum = 0.0f64;

    for i in 0..4 {
        let w = if weights[i].is_finite() && weights[i] > 0.0 {
            f64::from(weights[i])
        } else {
            0.0
        };
        let j = if (joints[i] as usize) < joint_count {
            joints[i]
        } else {
            0
        };
        clean_w[i] = w;
        clean_j[i] = j;
        sum += w;
    }

    let mut out = [0u32; 8];
    if sum <= 1e-12 {
        let j0 = clean_j[0];
        out[0] = (u32::from(j0) << 16) | 65535;
        return out;
    }

    let mut q = [0u32; 4];
    let mut frac = [(0usize, 0.0f64); 4];
    let mut total = 0u32;

    for i in 0..4 {
        let scaled = (clean_w[i] / sum) * 65535.0;
        let floored = scaled.floor().clamp(0.0, 65535.0) as u32;
        q[i] = floored;
        frac[i] = (i, scaled - f64::from(floored));
        total += floored;
    }

    if total < 65535 {
        let mut remainder = 65535 - total;
        frac.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (idx, _) in frac {
            if remainder == 0 {
                break;
            }
            if q[idx] < 65535 {
                q[idx] += 1;
                remainder -= 1;
            }
        }
    } else if total > 65535 {
        let mut excess = total - 65535;
        frac.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        for (idx, _) in frac {
            if excess == 0 {
                break;
            }
            let take = q[idx].min(excess);
            q[idx] -= take;
            excess -= take;
        }
    }

    for i in 0..4 {
        let j = if q[i] == 0 { 0 } else { clean_j[i] };
        out[i] = (u32::from(j) << 16) | q[i];
    }
    out
}

/// Computes the vertical grounding offset (`-min_y`) for a skinned mesh primitive so its lowest
/// vertex rests flush on the ground plane (`y == 0.0`).
fn compute_ground_shift_y(positions: &[[f32; 3]]) -> f32 {
    let mut min_y = f32::INFINITY;
    for p in positions {
        if p[1].is_finite() {
            min_y = min_y.min(p[1]);
        }
    }
    if min_y.is_finite() { -min_y } else { 0.0 }
}

/// Topologically orders the skin joints behind a synthetic ground-origin `"root"` joint (`0`,
/// `parent == -1`, matching `2855.fpa`'s `root` -> `pelvis` convention so `remove_root_motion`
/// preserves hip vertical bob and rotation), applies [`mixamo_to_hyper_yaw`] + `ground_shift_y`
/// to the Mixamo root joint (`1`), and returns the ordered joints, a remap table
/// `old_skin_idx -> new_idx`, and the ancestor transform above the Mixamo root joint.
fn build_ordered_joints(
    asset: &LoadedGlbAsset,
    skin_idx: usize,
    ground_shift_y: f32,
) -> Result<(Vec<OrderedJoint>, Vec<u16>, AncestorTransform), FernbankCookError> {
    let skin = asset
        .skins
        .get(skin_idx)
        .ok_or_else(|| FernbankCookError::MissingData(format!("skin {skin_idx} not found")))?;
    let joint_count = skin.joints.len();
    if joint_count == 0 || joint_count + 1 > FPSKIN01_MAX_JOINTS {
        return Err(FernbankCookError::InvalidSkin(format!(
            "joint count {} (including synthetic root) outside 2..={FPSKIN01_MAX_JOINTS}",
            joint_count + 1
        )));
    }

    let mut node_to_skin = BTreeMap::new();
    for (si, &node_idx) in skin.joints.iter().enumerate() {
        node_to_skin.insert(node_idx, si);
    }

    // Build parent-before-child topological ordering of skin indices.
    let mut visited = vec![false; joint_count];
    let mut in_stack = vec![false; joint_count];
    let mut topo_old_indices = Vec::with_capacity(joint_count);

    fn visit(
        si: usize,
        skin_joints: &[usize],
        nodes: &[crate::glb::GlbNode],
        node_to_skin: &BTreeMap<usize, usize>,
        visited: &mut [bool],
        in_stack: &mut [bool],
        out: &mut Vec<usize>,
    ) -> Result<(), FernbankCookError> {
        if visited[si] {
            return Ok(());
        }
        if in_stack[si] {
            return Err(FernbankCookError::InvalidSkin(
                "cycle detected in skin joint hierarchy".into(),
            ));
        }
        in_stack[si] = true;
        let node_idx = skin_joints[si];
        if let Some(parent_node) = nodes.get(node_idx).and_then(|n| n.parent)
            && let Some(&parent_si) = node_to_skin.get(&parent_node)
        {
            visit(
                parent_si,
                skin_joints,
                nodes,
                node_to_skin,
                visited,
                in_stack,
                out,
            )?;
        }
        in_stack[si] = false;
        visited[si] = true;
        out.push(si);
        Ok(())
    }

    for si in 0..joint_count {
        visit(
            si,
            &skin.joints,
            &asset.nodes,
            &node_to_skin,
            &mut visited,
            &mut in_stack,
            &mut topo_old_indices,
        )?;
    }

    let mut old_to_new = vec![0u16; joint_count];
    for (topo_idx, &old_si) in topo_old_indices.iter().enumerate() {
        // Reserve joint 0 for synthetic `"root"`; Mixamo joints occupy `1..=joint_count`.
        old_to_new[old_si] = (topo_idx + 1) as u16;
    }

    // Propagate any uniform ancestor scale (e.g. Blender/Mixamo `Armature` scale 0.01) into
    // joint translations so every joint keeps unit scale and |det| == 1.0 in meter space.
    let world_mats = asset.compute_node_world_matrices();
    let root_node_idx = skin.joints[topo_old_indices[0]];
    let (anc_scale, anc_rot, anc_trans) = asset
        .nodes
        .get(root_node_idx)
        .and_then(|n| n.parent)
        .and_then(|p| world_mats.get(p))
        .map(|m| m.to_scale_rotation_translation())
        .unwrap_or((Vec3::ONE, Quat::IDENTITY, Vec3::ZERO));

    let yaw_align = mixamo_to_hyper_yaw();
    let ground_shift = Vec3::new(0.0, ground_shift_y, 0.0);

    let mut ordered = Vec::with_capacity(joint_count + 1);
    // Joint 0: synthetic `"root"` at ground origin (0, 0, 0) with identity rotation, matching
    // `2855.fpa` (`root` -> `pelvis`) so `MountedMotion::sample_local(..., true)` strips only
    // root motion without freezing `mixamorig:Hips` vertical bounce or rotation.
    let root_trs_ue = encode_joint_trs(Vec3::ONE, Quat::IDENTITY, Vec3::ZERO);
    let _ = decode_joint_trs(root_trs_ue)?;
    ordered.push(OrderedJoint {
        node_index: usize::MAX,
        parent: -1,
        local_trs_ue: root_trs_ue,
        rest_scale: Vec3::ONE,
        rest_rot: Quat::IDENTITY,
        rest_trans: Vec3::ZERO,
        name: "root".to_owned(),
    });

    for (topo_idx, &old_si) in topo_old_indices.iter().enumerate() {
        let new_idx = topo_idx + 1;
        let node_idx = skin.joints[old_si];
        let node = asset.nodes.get(node_idx).ok_or_else(|| {
            FernbankCookError::InvalidSkin(format!("skin joint node {node_idx} out of bounds"))
        })?;

        let parent_new = node
            .parent
            .and_then(|p| node_to_skin.get(&p))
            .map(|&parent_old_si| i32::from(old_to_new[parent_old_si]))
            .unwrap_or(0);

        // `hyper_actor.rs::joint` requires joint 0 to have parent -1 and all i > 0 to have
        // 0 <= parent < i. Attach the Mixamo root (and any orphan root) to synthetic `root` (0).
        let parent = if topo_idx == 0 || parent_new < 0 || parent_new >= new_idx as i32 {
            0
        } else {
            parent_new
        };

        let raw_t = Vec3::from_array(node.translation);
        let raw_r = normalize_quat_or_identity(Quat::from_array(node.rotation));
        let raw_s = Vec3::from_array(node.scale);

        let (scale, rot, trans_m) = if topo_idx == 0 {
            let orig_rot = normalize_quat_or_identity(anc_rot * raw_r);
            let orig_trans = anc_trans + anc_rot * (anc_scale * raw_t);
            (
                raw_s,
                normalize_quat_or_identity(yaw_align * orig_rot),
                yaw_align * orig_trans + ground_shift,
            )
        } else {
            (raw_s, raw_r, anc_scale * raw_t)
        };

        let local_trs_ue = encode_joint_trs(scale, rot, trans_m);
        // Validate immediately against `hyper_actor.rs::joint` rules.
        let _ = decode_joint_trs(local_trs_ue)?;

        let name = node
            .name
            .clone()
            .unwrap_or_else(|| format!("joint_{new_idx}"));

        ordered.push(OrderedJoint {
            node_index: node_idx,
            parent,
            local_trs_ue,
            rest_scale: scale,
            rest_rot: rot,
            rest_trans: trans_m,
            name,
        });
    }

    Ok((
        ordered,
        old_to_new,
        AncestorTransform {
            scale: anc_scale,
            rot: anc_rot,
            trans: anc_trans,
        },
    ))
}

/// Extracts the first embedded PNG image (base-color texture) directly from a GLB container.
pub fn extract_embedded_png_from_glb(
    glb_bytes: &[u8],
) -> Result<Option<Vec<u8>>, FernbankCookError> {
    let gltf = parse_gltf_from_slice_checked(glb_bytes)?;
    let Some(blob) = gltf.blob.as_deref() else {
        return Ok(None);
    };

    for image in gltf.images() {
        if let gltf::image::Source::View { view, mime_type } = image.source()
            && mime_type == "image/png"
        {
            let start = view.offset();
            let end = start.saturating_add(view.length());
            if end > blob.len() {
                return Err(FernbankCookError::MissingData(format!(
                    "embedded PNG buffer view {start}..{end} exceeds GLB BIN chunk ({})",
                    blob.len()
                )));
            }
            let png = &blob[start..end];
            if png.len() < 8 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
                return Err(FernbankCookError::MissingData(
                    "embedded image declared image/png but lacks PNG signature".into(),
                ));
            }
            return Ok(Some(png.to_vec()));
        }
    }
    Ok(None)
}

/// Encodes a parsed [`LoadedGlbAsset`] (first skinned mesh) into an `FPSKIN01` binary buffer.
pub fn encode_glb_to_fpskin01(
    asset: &LoadedGlbAsset,
    material_id: u32,
) -> Result<Vec<u8>, FernbankCookError> {
    let (mesh_idx, skin_idx) = asset
        .nodes
        .iter()
        .find_map(|n| match (n.mesh_index, n.skin_index) {
            (Some(m), Some(s)) => Some((m, s)),
            _ => None,
        })
        .ok_or_else(|| {
            FernbankCookError::MissingData("no skinned mesh node found in GLB".into())
        })?;

    let mesh = asset
        .meshes
        .get(mesh_idx)
        .ok_or_else(|| FernbankCookError::MissingData(format!("mesh {mesh_idx} not found")))?;
    let prim = mesh.primitives.first().ok_or_else(|| {
        FernbankCookError::MissingData(format!("mesh {mesh_idx} has no primitives"))
    })?;
    if prim.mode != GlbPrimitiveMode::Triangles {
        return Err(FernbankCookError::InvalidSkin(format!(
            "unsupported primitive mode {:?} (expected Triangles)",
            prim.mode
        )));
    }

    let ground_shift_y = compute_ground_shift_y(&prim.positions);
    let ground_shift = Vec3::new(0.0, ground_shift_y, 0.0);
    let yaw_align = mixamo_to_hyper_yaw();

    let (ordered_joints, old_to_new, _) = build_ordered_joints(asset, skin_idx, ground_shift_y)?;
    let joint_count = ordered_joints.len();

    let nv = prim.positions.len();
    if nv == 0 || nv > 1_000_000 {
        return Err(FernbankCookError::InvalidSkin(format!(
            "vertex count {nv} outside 1..=1_000_000"
        )));
    }

    let indices: Vec<u32> = match &prim.indices {
        Some(ix) => ix.clone(),
        None => (0..nv as u32).collect(),
    };
    let ni = indices.len();
    if !(3..=6_000_000).contains(&ni) || !ni.is_multiple_of(3) {
        return Err(FernbankCookError::InvalidSkin(format!(
            "index count {ni} invalid (must be 3..=6_000_000 and multiple of 3)"
        )));
    }
    if indices.iter().any(|&idx| idx as usize >= nv) {
        return Err(FernbankCookError::InvalidSkin(
            "index out of vertex bounds".into(),
        ));
    }

    let mut out =
        Vec::with_capacity(24 + joint_count * 64 + 8 + nv * FPSKIN01_VERTEX_STRIDE + ni * 4);

    // 1. Header: magic + (joints, nv, ni, np)
    out.extend_from_slice(FPSKIN01_MAGIC);
    out.extend_from_slice(&(joint_count as u32).to_le_bytes());
    out.extend_from_slice(&(nv as u32).to_le_bytes());
    out.extend_from_slice(&(ni as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // np = 1 submesh with dedicated Fernbank material

    // 2. Joint table
    for j in &ordered_joints {
        out.extend_from_slice(&(j.parent as u32).to_le_bytes());
        for f in j.local_trs_ue {
            out.extend_from_slice(&f.to_le_bytes());
        }
        let name_bytes = j.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            FernbankCookError::InvalidSkin(format!("joint name too long: {}", j.name))
        })?;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }

    // 3. Submesh part table (np = 1)
    out.extend_from_slice(&material_id.to_le_bytes());
    out.extend_from_slice(&(ni as u32).to_le_bytes());

    // 4. Vertex buffer (64 bytes per vertex)
    for vi in 0..nv {
        let pos = yaw_align * Vec3::from_array(prim.positions[vi]) + ground_shift;
        let norm = yaw_align
            * prim
                .normals
                .get(vi)
                .copied()
                .map(Vec3::from_array)
                .unwrap_or(Vec3::Y);
        let uv = prim.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
        let raw_j = prim.joints_0.get(vi).copied().unwrap_or([0, 0, 0, 0]);
        let raw_w = prim
            .weights_0
            .get(vi)
            .copied()
            .unwrap_or([1.0, 0.0, 0.0, 0.0]);

        let remapped_j = [
            old_to_new.get(raw_j[0] as usize).copied().unwrap_or(0),
            old_to_new.get(raw_j[1] as usize).copied().unwrap_or(0),
            old_to_new.get(raw_j[2] as usize).copied().unwrap_or(0),
            old_to_new.get(raw_j[3] as usize).copied().unwrap_or(0),
        ];

        let enc_p = encode_position_ue_cm(pos);
        let enc_n = encode_normal_ue(norm);
        let packed_w = pack_skin_weights_65535(remapped_j, raw_w, joint_count);

        for f in enc_p {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in enc_n {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in uv {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for w in packed_w {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    // 5. Index buffer
    for idx in indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }

    Ok(out)
}

/// Decodes and strictly validates an `FPSKIN01` binary buffer using the exact parser rules and
/// invariants of `foreplay-player::hyper_actor`.
pub fn decode_and_verify_fpskin01(data: &[u8]) -> Result<Fpskin01Summary, FernbankCookError> {
    let mut cursor = data;
    let mut take = |n: usize| -> Result<&[u8], FernbankCookError> {
        let (head, tail) = cursor.split_at_checked(n).ok_or_else(|| {
            FernbankCookError::InvalidFpskin01("truncated FPSKIN01 buffer".into())
        })?;
        cursor = tail;
        Ok(head)
    };
    let read_u32 = |buf: &[u8]| u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let read_f32 = |buf: &[u8]| f32::from_bits(read_u32(buf));

    let magic = take(8)?;
    if magic != FPSKIN01_MAGIC {
        return Err(FernbankCookError::InvalidFpskin01(
            "expected FPSKIN01 magic".into(),
        ));
    }

    let joints = read_u32(take(4)?) as usize;
    let nv = read_u32(take(4)?);
    let ni = read_u32(take(4)?);
    let np = read_u32(take(4)?);
    if !(1..=FPSKIN01_MAX_JOINTS).contains(&joints)
        || !(1..=1_000_000).contains(&nv)
        || !(3..=6_000_000).contains(&ni)
        || !(1..=256).contains(&np)
    {
        return Err(FernbankCookError::InvalidFpskin01(
            "header counts out of bounds".into(),
        ));
    }

    let mut joint_names = Vec::with_capacity(joints);
    let mut bind = Vec::with_capacity(joints);
    let mut min_bind_det_abs = f32::INFINITY;

    for i in 0..joints {
        let parent = read_u32(take(4)?) as i32;
        let mut t = [0.0f32; 10];
        for slot in &mut t {
            *slot = read_f32(take(4)?);
        }
        let n_bytes = take(2)?;
        let n = u16::from_le_bytes([n_bytes[0], n_bytes[1]]) as usize;
        let name = std::str::from_utf8(take(n)?)
            .map_err(|e| FernbankCookError::InvalidFpskin01(e.to_string()))?
            .to_owned();

        if parent >= i as i32 || parent < if i == 0 { -1 } else { 0 } {
            return Err(FernbankCookError::InvalidFpskin01(format!(
                "invalid parent {parent} for joint {i} ({name})"
            )));
        }
        let local = decode_joint_trs(t)?;
        let component = if i == 0 {
            local
        } else {
            bind[parent as usize] * local
        };
        let det_abs = component.determinant().abs();
        if !component.is_finite() || det_abs < 1e-7 {
            return Err(FernbankCookError::InvalidFpskin01(format!(
                "singular bind matrix at joint {i} ({name})"
            )));
        }
        min_bind_det_abs = min_bind_det_abs.min(det_abs);
        bind.push(component);
        joint_names.push(name);
    }

    let mut material_ids = Vec::with_capacity(np as usize);
    let mut start = 0u32;
    for _ in 0..np {
        let id = read_u32(take(4)?);
        let count = read_u32(take(4)?);
        if count > ni.saturating_sub(start) || count % 3 != 0 {
            return Err(FernbankCookError::InvalidFpskin01(
                "invalid submesh index range".into(),
            ));
        }
        material_ids.push(id);
        start += count;
    }
    if start != ni {
        return Err(FernbankCookError::InvalidFpskin01(
            "submesh index counts do not sum to ni".into(),
        ));
    }

    let v_bytes = take(nv as usize * FPSKIN01_VERTEX_STRIDE)?;
    let ix_bytes = take(ni as usize * 4)?;
    if !cursor.is_empty() {
        return Err(FernbankCookError::InvalidFpskin01(format!(
            "{} trailing bytes at end of FPSKIN01",
            cursor.len()
        )));
    }

    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

    for (vi, row) in v_bytes.chunks_exact(FPSKIN01_VERTEX_STRIDE).enumerate() {
        for f_bytes in row[..32].chunks_exact(4) {
            if !read_f32(f_bytes).is_finite() {
                return Err(FernbankCookError::InvalidFpskin01(format!(
                    "non-finite float attribute at vertex {vi}"
                )));
            }
        }
        let mut weight_sum = 0u32;
        for w_bytes in row[32..].chunks_exact(4) {
            let packed = read_u32(w_bytes);
            let joint_idx = packed >> 16;
            let weight = packed & 65535;
            if joint_idx >= joints as u32 {
                return Err(FernbankCookError::InvalidFpskin01(format!(
                    "joint index {joint_idx} >= {joints} at vertex {vi}"
                )));
            }
            weight_sum += weight;
        }
        if weight_sum != 65535 {
            return Err(FernbankCookError::InvalidFpskin01(format!(
                "weight sum {weight_sum} != 65535 at vertex {vi}"
            )));
        }

        let raw_p = [
            read_f32(&row[0..4]),
            read_f32(&row[4..8]),
            read_f32(&row[8..12]),
        ];
        let pos_m = decode_position_ue_cm(raw_p);
        aabb_min = aabb_min.min(pos_m);
        aabb_max = aabb_max.max(pos_m);
    }

    for ix in ix_bytes.chunks_exact(4) {
        if read_u32(ix) >= nv {
            return Err(FernbankCookError::InvalidFpskin01(
                "index out of bounds".into(),
            ));
        }
    }

    Ok(Fpskin01Summary {
        joint_count: joints,
        joint_names,
        vertex_count: nv,
        index_count: ni,
        triangle_count: ni / 3,
        part_count: np,
        material_ids,
        aabb_min: aabb_min.to_array(),
        aabb_max: aabb_max.to_array(),
        height_meters: aabb_max.y - aabb_min.y,
        min_bind_det_abs,
    })
}

/// Samples a `Vec3` track (handling `Linear`, `Step`, and `CubicSpline` stride-3 layouts) at `t`.
fn sample_glb_vec3(
    timestamps: &[f32],
    values: &[[f32; 3]],
    interpolation: GlbInterpolation,
    t: f32,
) -> Option<Vec3> {
    if timestamps.is_empty() || values.is_empty() {
        return None;
    }
    let key_at = |idx: usize| -> Vec3 {
        let raw = if interpolation == GlbInterpolation::CubicSpline {
            values
                .get(idx * 3 + 1)
                .or_else(|| values.last())
                .copied()
                .unwrap_or([0.0, 0.0, 0.0])
        } else {
            values
                .get(idx)
                .or_else(|| values.last())
                .copied()
                .unwrap_or([0.0, 0.0, 0.0])
        };
        let v = Vec3::from_array(raw);
        if v.is_finite() { v } else { Vec3::ZERO }
    };

    let last = timestamps.len() - 1;
    if t <= timestamps[0] || last == 0 {
        return Some(key_at(0));
    }
    if t >= timestamps[last] {
        return Some(key_at(last));
    }
    let hi = timestamps.partition_point(|&ts| ts < t).clamp(1, last);
    let lo = hi - 1;
    if interpolation == GlbInterpolation::Step {
        return Some(key_at(lo));
    }
    let span = timestamps[hi] - timestamps[lo];
    let alpha = if span > 1e-7 {
        ((t - timestamps[lo]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Some(key_at(lo).lerp(key_at(hi), alpha))
}

/// Samples a `Quat` track (handling `Linear`, `Step`, and `CubicSpline` stride-3 layouts) at `t`.
fn sample_glb_quat(
    timestamps: &[f32],
    values: &[[f32; 4]],
    interpolation: GlbInterpolation,
    t: f32,
) -> Option<Quat> {
    if timestamps.is_empty() || values.is_empty() {
        return None;
    }
    let key_at = |idx: usize| -> Quat {
        let raw = if interpolation == GlbInterpolation::CubicSpline {
            values
                .get(idx * 3 + 1)
                .or_else(|| values.last())
                .copied()
                .unwrap_or([0.0, 0.0, 0.0, 1.0])
        } else {
            values
                .get(idx)
                .or_else(|| values.last())
                .copied()
                .unwrap_or([0.0, 0.0, 0.0, 1.0])
        };
        normalize_quat_or_identity(Quat::from_array(raw))
    };

    let last = timestamps.len() - 1;
    if t <= timestamps[0] || last == 0 {
        return Some(key_at(0));
    }
    if t >= timestamps[last] {
        return Some(key_at(last));
    }
    let hi = timestamps.partition_point(|&ts| ts < t).clamp(1, last);
    let lo = hi - 1;
    if interpolation == GlbInterpolation::Step {
        return Some(key_at(lo));
    }
    let span = timestamps[hi] - timestamps[lo];
    let alpha = if span > 1e-7 {
        ((t - timestamps[lo]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let a = key_at(lo);
    let mut b = key_at(hi);
    if a.dot(b) < 0.0 {
        b = -b;
    }
    Some(normalize_quat_or_identity(a.slerp(b, alpha)))
}

/// Extracts a native glTF animation clip onto the topologically sorted skeleton at uniform `fps`.
fn extract_glb_clip_onto_skeleton(
    clip: &GlbAnimationClip,
    joints: &[OrderedJoint],
    ancestor: AncestorTransform,
    ground_shift_y: f32,
    role: &str,
    fps: u32,
) -> CookedClip {
    let mut node_to_joint = BTreeMap::new();
    for (ji, j) in joints.iter().enumerate() {
        if j.node_index != usize::MAX {
            node_to_joint.insert(j.node_index, ji);
        }
    }

    let yaw_align = mixamo_to_hyper_yaw();
    let ground_shift = Vec3::new(0.0, ground_shift_y, 0.0);

    let last_tick = (f64::from(clip.duration.max(0.1)) * f64::from(fps))
        .round()
        .max(1.0) as u32;
    let duration = f64::from(last_tick) / f64::from(fps);

    let mut seen: BTreeSet<(usize, u8)> = BTreeSet::new();
    let mut tracks = Vec::new();

    for track in &clip.tracks {
        let Some(&joint) = node_to_joint.get(&track.target_node) else {
            continue;
        };
        let prop_kind = match track.property {
            GlbAnimationProperty::Translation => 0u8,
            GlbAnimationProperty::Rotation => 1u8,
            GlbAnimationProperty::Scale => 2u8,
            GlbAnimationProperty::MorphWeights => continue,
        };
        if !seen.insert((joint, prop_kind)) {
            continue;
        }
        if track.timestamps.is_empty() {
            continue;
        }

        match &track.values {
            GlbTrackValues::Translations(vals) if prop_kind == 0 => {
                let mut keys = Vec::with_capacity((last_tick + 1) as usize);
                for tick in 0..=last_tick {
                    let t = tick as f32 / fps as f32;
                    let raw_t = sample_glb_vec3(&track.timestamps, vals, track.interpolation, t)
                        .unwrap_or(Vec3::ZERO);
                    let trans_m = if joint == 1 {
                        let orig = ancestor.trans + ancestor.rot * (ancestor.scale * raw_t);
                        yaw_align * orig + ground_shift
                    } else {
                        ancestor.scale * raw_t
                    };
                    keys.push((tick, trans_m));
                }
                tracks.push(CookedTrack::Translation { joint, keys });
            }
            GlbTrackValues::Rotations(vals) if prop_kind == 1 => {
                let mut keys = Vec::with_capacity((last_tick + 1) as usize);
                for tick in 0..=last_tick {
                    let t = tick as f32 / fps as f32;
                    let raw_r = sample_glb_quat(&track.timestamps, vals, track.interpolation, t)
                        .unwrap_or(Quat::IDENTITY);
                    let rot = if joint == 1 {
                        normalize_quat_or_identity(yaw_align * ancestor.rot * raw_r)
                    } else {
                        normalize_quat_or_identity(raw_r)
                    };
                    keys.push((tick, rot));
                }
                tracks.push(CookedTrack::Rotation { joint, keys });
            }
            GlbTrackValues::Scales(vals) if prop_kind == 2 => {
                let mut keys = Vec::with_capacity((last_tick + 1) as usize);
                for tick in 0..=last_tick {
                    let t = tick as f32 / fps as f32;
                    let raw_s = sample_glb_vec3(&track.timestamps, vals, track.interpolation, t)
                        .unwrap_or(Vec3::ONE);
                    let s = if raw_s.is_finite() && raw_s.abs().min_element() > 1e-4 {
                        raw_s
                    } else {
                        Vec3::ONE
                    };
                    keys.push((tick, s));
                }
                tracks.push(CookedTrack::Scale { joint, keys });
            }
            _ => {}
        }
    }

    CookedClip {
        role: role.to_owned(),
        index_filename: format!("fernbank_{role}.fpclip"),
        duration,
        fps,
        tracks,
    }
}

/// Finds a joint index by case-insensitive suffix (e.g. `"hips"`, `"spine2"`, `"head"`).
fn find_joint_suffix(joints: &[OrderedJoint], suffix: &str) -> Option<usize> {
    joints.iter().position(|j| {
        let lower = j.name.to_ascii_lowercase();
        let trimmed = lower.rsplit(':').next().unwrap_or(lower.as_str());
        trimmed == suffix
    })
}

/// Synthesizes a smooth, loop-seamless procedural animation clip onto the exact `joints` skeleton
/// for any Fernbank resident role (`idle`, `break_0`, `break_1`, `montage_1017`, `single_*`, or
/// fallback `walk`/`run`).
fn synthesize_procedural_clip(joints: &[OrderedJoint], role: &str, fps: u32) -> CookedClip {
    let duration_s: f64 = match role {
        "idle" | "single_2113" | "break_0" | "single_2563" => 4.0,
        "break_1" => 6.0,
        "montage_1017" => 0.9,
        "walk" => 1.0,
        "run" => 0.65,
        "single_2558" => 1.4,
        "single_2559" | "single_2560" => 1.8,
        "single_2564" => 3.0,
        _ => 2.0,
    };
    let last_tick = (duration_s * f64::from(fps)).round().max(1.0) as u32;
    let duration = f64::from(last_tick) / f64::from(fps);

    let hips = find_joint_suffix(joints, "hips").unwrap_or(1.min(joints.len().saturating_sub(1)));
    let yaw_align = mixamo_to_hyper_yaw();
    let spine = find_joint_suffix(joints, "spine");
    let spine1 = find_joint_suffix(joints, "spine1");
    let spine2 = find_joint_suffix(joints, "spine2");
    let neck = find_joint_suffix(joints, "neck");
    let head = find_joint_suffix(joints, "head");
    let l_shoulder = find_joint_suffix(joints, "leftshoulder");
    let r_shoulder = find_joint_suffix(joints, "rightshoulder");
    let l_arm = find_joint_suffix(joints, "leftarm");
    let r_arm = find_joint_suffix(joints, "rightarm");
    let l_forearm = find_joint_suffix(joints, "leftforearm");
    let r_forearm = find_joint_suffix(joints, "rightforearm");
    let l_upleg = find_joint_suffix(joints, "leftupleg");
    let r_upleg = find_joint_suffix(joints, "rightupleg");
    let l_leg = find_joint_suffix(joints, "leftleg");
    let r_leg = find_joint_suffix(joints, "rightleg");

    let mut rot_channels: BTreeMap<usize, Vec<(u32, Quat)>> = BTreeMap::new();
    let mut trans_channels: BTreeMap<usize, Vec<(u32, Vec3)>> = BTreeMap::new();

    let push_rot = |map: &mut BTreeMap<usize, Vec<(u32, Quat)>>,
                    joint_opt: Option<usize>,
                    tick: u32,
                    delta: Quat| {
        if let Some(j) = joint_opt {
            let rest = joints[j].rest_rot;
            let q = normalize_quat_or_identity(rest * delta);
            map.entry(j).or_default().push((tick, q));
        }
    };
    let push_trans =
        |map: &mut BTreeMap<usize, Vec<(u32, Vec3)>>, joint: usize, tick: u32, offset_m: Vec3| {
            let rest = joints[joint].rest_trans;
            // Rotate Mixamo-space hip offsets (X=lateral, Y=up, Z=forward) into Hyper actor space.
            map.entry(joint)
                .or_default()
                .push((tick, rest + yaw_align * offset_m));
        };

    let tau = std::f32::consts::TAU;
    for tick in 0..=last_tick {
        let u = tick as f32 / last_tick as f32;
        let phase = tau * u;
        let s1 = phase.sin();
        let c1 = phase.cos();
        let s2 = (2.0 * phase).sin();

        match role {
            "idle" | "single_2113" => {
                // Calm standing breathing & subtle weight sway.
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.008 * s1, 0.004 * s2, 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    Some(hips),
                    tick,
                    Quat::from_rotation_z(0.012 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    spine,
                    tick,
                    Quat::from_rotation_x(0.018 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    spine2,
                    tick,
                    Quat::from_rotation_x(0.022 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    head,
                    tick,
                    Quat::from_rotation_y(0.04 * s1) * Quat::from_rotation_x(0.015 * c1),
                );
                push_rot(
                    &mut rot_channels,
                    l_arm,
                    tick,
                    Quat::from_rotation_z(0.025 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_arm,
                    tick,
                    Quat::from_rotation_z(-0.025 * s1),
                );
            }
            "break_0" => {
                // Idle fidget: shoulder roll + gentle torso twist + weight shift.
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.022 * s1, -0.006 * s2.abs(), 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    Some(hips),
                    tick,
                    Quat::from_rotation_y(0.05 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    spine1,
                    tick,
                    Quat::from_rotation_y(0.08 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    spine2,
                    tick,
                    Quat::from_rotation_x(0.04 * s2),
                );
                push_rot(
                    &mut rot_channels,
                    l_shoulder,
                    tick,
                    Quat::from_rotation_z(0.08 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_shoulder,
                    tick,
                    Quat::from_rotation_z(-0.08 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_forearm,
                    tick,
                    Quat::from_rotation_x(0.12 * s1.max(0.0)),
                );
                push_rot(
                    &mut rot_channels,
                    r_forearm,
                    tick,
                    Quat::from_rotation_x(0.12 * (-s1).max(0.0)),
                );
                push_rot(
                    &mut rot_channels,
                    head,
                    tick,
                    Quat::from_rotation_z(0.07 * s1),
                );
            }
            "break_1" => {
                // Idle scan: look smoothly left, pause, then right.
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.010 * s1, 0.004 * s2, 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    spine2,
                    tick,
                    Quat::from_rotation_y(0.10 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    neck,
                    tick,
                    Quat::from_rotation_y(0.16 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    head,
                    tick,
                    Quat::from_rotation_y(0.32 * s1) * Quat::from_rotation_x(0.04 * s2),
                );
                push_rot(
                    &mut rot_channels,
                    l_arm,
                    tick,
                    Quat::from_rotation_x(0.04 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_arm,
                    tick,
                    Quat::from_rotation_x(-0.04 * s1),
                );
            }
            "montage_1017" => {
                // Jump / react montage: quick anticipation crouch -> hop -> soft landing.
                let arc = (std::f32::consts::PI * u).sin();
                let crouch = if u < 0.2 {
                    -0.06 * (u / 0.2)
                } else if u > 0.85 {
                    -0.04 * ((1.0 - u) / 0.15)
                } else {
                    0.0
                };
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.0, 0.22 * arc + crouch, 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    spine,
                    tick,
                    Quat::from_rotation_x(0.14 * (1.0 - arc)),
                );
                push_rot(
                    &mut rot_channels,
                    l_arm,
                    tick,
                    Quat::from_rotation_x(-0.45 * arc),
                );
                push_rot(
                    &mut rot_channels,
                    r_arm,
                    tick,
                    Quat::from_rotation_x(-0.45 * arc),
                );
                push_rot(
                    &mut rot_channels,
                    l_upleg,
                    tick,
                    Quat::from_rotation_x(-0.35 * arc),
                );
                push_rot(
                    &mut rot_channels,
                    r_upleg,
                    tick,
                    Quat::from_rotation_x(-0.35 * arc),
                );
                push_rot(
                    &mut rot_channels,
                    l_leg,
                    tick,
                    Quat::from_rotation_x(0.55 * arc),
                );
                push_rot(
                    &mut rot_channels,
                    r_leg,
                    tick,
                    Quat::from_rotation_x(0.55 * arc),
                );
            }
            "single_2555" | "single_2556" | "single_2558" => {
                // Swimming forward / backward / sprint: prone tilt + alternating stroke & flutter kick.
                let dir = if role == "single_2555" { -1.0 } else { 1.0 };
                let amp = if role == "single_2558" { 1.3 } else { 1.0 };
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.0, 0.03 * s2, 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    Some(hips),
                    tick,
                    Quat::from_rotation_x(0.45 * dir) * Quat::from_rotation_z(0.08 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    spine2,
                    tick,
                    Quat::from_rotation_y(0.12 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_arm,
                    tick,
                    Quat::from_rotation_x(-0.65 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_arm,
                    tick,
                    Quat::from_rotation_x(0.65 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_upleg,
                    tick,
                    Quat::from_rotation_x(0.28 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_upleg,
                    tick,
                    Quat::from_rotation_x(-0.28 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_leg,
                    tick,
                    Quat::from_rotation_x(0.25 * (0.5 + 0.5 * s1)),
                );
                push_rot(
                    &mut rot_channels,
                    r_leg,
                    tick,
                    Quat::from_rotation_x(0.25 * (0.5 - 0.5 * s1)),
                );
            }
            "single_2557" | "single_2559" | "single_2560" | "single_2564" => {
                // Treading water (idle / strafe left / strafe right / cough).
                let lean = match role {
                    "single_2559" => 0.16,
                    "single_2560" => -0.16,
                    _ => 0.0,
                };
                let cough = if role == "single_2564" {
                    0.16 * s2.max(0.0)
                } else {
                    0.0
                };
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.015 * s1, 0.035 * s1, 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    Some(hips),
                    tick,
                    Quat::from_rotation_z(lean + 0.04 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    spine2,
                    tick,
                    Quat::from_rotation_x(0.08 + cough),
                );
                push_rot(
                    &mut rot_channels,
                    head,
                    tick,
                    Quat::from_rotation_x(-0.06 + cough),
                );
                push_rot(
                    &mut rot_channels,
                    l_arm,
                    tick,
                    Quat::from_rotation_z(0.28 + 0.18 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_arm,
                    tick,
                    Quat::from_rotation_z(-0.28 - 0.18 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_upleg,
                    tick,
                    Quat::from_rotation_x(-0.22 + 0.16 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_upleg,
                    tick,
                    Quat::from_rotation_x(-0.22 - 0.16 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_leg,
                    tick,
                    Quat::from_rotation_x(0.35 + 0.15 * c1),
                );
                push_rot(
                    &mut rot_channels,
                    r_leg,
                    tick,
                    Quat::from_rotation_x(0.35 - 0.15 * c1),
                );
            }
            "single_2563" => {
                // Buoyant supine float drift.
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.02 * s1, 0.025 * c1, 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    Some(hips),
                    tick,
                    Quat::from_rotation_x(-0.55) * Quat::from_rotation_z(0.05 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_arm,
                    tick,
                    Quat::from_rotation_z(0.35 + 0.05 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_arm,
                    tick,
                    Quat::from_rotation_z(-0.35 - 0.05 * s1),
                );
                push_rot(
                    &mut rot_channels,
                    head,
                    tick,
                    Quat::from_rotation_y(0.06 * s1),
                );
            }
            _ => {
                // Fallback procedural locomotion (`walk` / `run`).
                let amp = if role == "run" { 1.45 } else { 1.0 };
                push_trans(
                    &mut trans_channels,
                    hips,
                    tick,
                    Vec3::new(0.0, 0.03 * amp * s2.abs(), 0.0),
                );
                push_rot(
                    &mut rot_channels,
                    spine,
                    tick,
                    Quat::from_rotation_y(0.08 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_upleg,
                    tick,
                    Quat::from_rotation_x(0.35 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_upleg,
                    tick,
                    Quat::from_rotation_x(-0.35 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    l_leg,
                    tick,
                    Quat::from_rotation_x(0.45 * amp * s1.max(0.0)),
                );
                push_rot(
                    &mut rot_channels,
                    r_leg,
                    tick,
                    Quat::from_rotation_x(0.45 * amp * (-s1).max(0.0)),
                );
                push_rot(
                    &mut rot_channels,
                    l_arm,
                    tick,
                    Quat::from_rotation_x(-0.30 * amp * s1),
                );
                push_rot(
                    &mut rot_channels,
                    r_arm,
                    tick,
                    Quat::from_rotation_x(0.30 * amp * s1),
                );
            }
        }
    }

    let mut tracks = Vec::with_capacity(trans_channels.len() + rot_channels.len());
    for (joint, keys) in trans_channels {
        tracks.push(CookedTrack::Translation { joint, keys });
    }
    for (joint, keys) in rot_channels {
        tracks.push(CookedTrack::Rotation { joint, keys });
    }

    CookedClip {
        role: role.to_owned(),
        index_filename: format!("fernbank_{role}.fpclip"),
        duration,
        fps,
        tracks,
    }
}

/// Encodes a valid `FPMOUNT1` `.fpclip` index binary matching `foreplay-core::mounted_motion`.
///
/// The 9 channel offsets per joint are zeroed because keyframe tracks are carried in the paired
/// native `FPPOSE01` `.fpclip.fp` packet bound via `crc32_ieee(fpclip_bytes)`.
fn encode_fpmount1_fpclip(
    joints: &[OrderedJoint],
    duration: f64,
) -> Result<Vec<u8>, FernbankCookError> {
    if joints.is_empty() || joints.len() > 4096 {
        return Err(FernbankCookError::InvalidClip(format!(
            "joint count {} outside 1..=4096",
            joints.len()
        )));
    }
    if !(0.0..=36000.0).contains(&duration) || !duration.is_finite() || duration <= 0.0 {
        return Err(FernbankCookError::InvalidClip(format!(
            "invalid clip duration {duration}"
        )));
    }

    let mut out = Vec::with_capacity(28 + joints.len() * 100);
    out.extend_from_slice(FPMOUNT1_MAGIC);
    out.extend_from_slice(&0u32.to_le_bytes()); // source_len (native packet holds tracks)
    out.extend_from_slice(&crc32_ieee(&[]).to_le_bytes()); // source_crc for empty source
    out.extend_from_slice(&(joints.len() as u32).to_le_bytes());
    out.extend_from_slice(&duration.to_le_bytes());

    for j in joints {
        out.extend_from_slice(&(j.parent as u32).to_le_bytes());
        for f in j.local_trs_ue {
            out.extend_from_slice(&f.to_le_bytes());
        }
        // 9 channel offsets (all 0: tracks live in native FPPOSE01 packet)
        for _ in 0..9 {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        let name_bytes = j.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            FernbankCookError::InvalidClip(format!("joint name too long: {}", j.name))
        })?;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }

    Ok(out)
}

/// Decodes and strictly validates an `FPMOUNT1` `.fpclip` binary against the exact parser rules
/// of `foreplay-core::mounted_motion::MountedMotion::read_channels`.
pub fn decode_and_verify_fpmount1(data: &[u8]) -> Result<Fpmount1Summary, FernbankCookError> {
    let mut cursor = data;
    let mut take = |n: usize| -> Result<&[u8], FernbankCookError> {
        let (head, tail) = cursor
            .split_at_checked(n)
            .ok_or_else(|| FernbankCookError::InvalidClip("truncated FPMOUNT1 buffer".into()))?;
        cursor = tail;
        Ok(head)
    };
    let read_u32 = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let read_f32 = |b: &[u8]| f32::from_bits(read_u32(b));

    let magic = take(8)?;
    if magic != FPMOUNT1_MAGIC {
        return Err(FernbankCookError::InvalidClip(
            "expected FPMOUNT1 magic".into(),
        ));
    }
    let _source_len = read_u32(take(4)?);
    let _source_crc = read_u32(take(4)?);
    let n = read_u32(take(4)?) as usize;
    let dur_bytes = take(8)?;
    let duration = f64::from_le_bytes([
        dur_bytes[0],
        dur_bytes[1],
        dur_bytes[2],
        dur_bytes[3],
        dur_bytes[4],
        dur_bytes[5],
        dur_bytes[6],
        dur_bytes[7],
    ]);
    if !(1..=4096).contains(&n) || !(0.0..=36000.0).contains(&duration) || duration <= 0.0 {
        return Err(FernbankCookError::InvalidClip(
            "invalid FPMOUNT1 joint count or duration".into(),
        ));
    }

    let mut parents = Vec::with_capacity(n);
    let mut joint_names = Vec::with_capacity(n);
    for i in 0..n {
        let parent = read_u32(take(4)?) as i32;
        if parent < if i == 0 { -1 } else { 0 } || parent >= i as i32 {
            return Err(FernbankCookError::InvalidClip(format!(
                "invalid parent {parent} for joint {i}"
            )));
        }
        parents.push(parent);
        let mut trs = [0.0f32; 10];
        for slot in &mut trs {
            *slot = read_f32(take(4)?);
        }
        let _ = decode_joint_trs(trs)?;
        let _offsets = take(36)?;
        let len_b = take(2)?;
        let len = u16::from_le_bytes([len_b[0], len_b[1]]) as usize;
        let name = std::str::from_utf8(take(len)?)
            .map_err(|e| FernbankCookError::InvalidClip(e.to_string()))?;
        if name.is_empty() {
            return Err(FernbankCookError::InvalidClip("empty joint name".into()));
        }
        joint_names.push(name.to_owned());
    }

    if !cursor.is_empty() {
        return Err(FernbankCookError::InvalidClip(format!(
            "{} trailing bytes at end of FPMOUNT1",
            cursor.len()
        )));
    }

    Ok(Fpmount1Summary {
        joint_count: n,
        joint_names,
        parents,
        duration,
    })
}

/// Encodes one track into the `FPPOSE01` wire format (exact mirror of
/// `foreplay-core/src/mounted_motion/cooked.rs::encode`).
fn encode_fppose01_track<T: Copy, const N: usize>(
    out: &mut Vec<u8>,
    kind: u8,
    joint: usize,
    fps: u32,
    keys: &[(u32, T)],
    to_array: impl Fn(T) -> [f32; N],
) -> Result<(), FernbankCookError> {
    const UNIFORM: u8 = 4;
    const REPEAT: u8 = 8;

    let Some(&(start, first_val)) = keys.first() else {
        return Err(FernbankCookError::InvalidClip("empty track keys".into()));
    };
    let first = to_array(first_val);
    let stride = if keys.len() >= 2 {
        keys[1].0.checked_sub(start).ok_or_else(|| {
            FernbankCookError::InvalidClip("non-monotonic track timestamps".into())
        })?
    } else {
        0
    };
    let mut uniform = keys.len() >= 3 && stride > 0;
    let mut repeat = keys.len() > 1;
    for (i, &(t, v)) in keys.iter().enumerate() {
        uniform &= stride
            .checked_mul(i as u32)
            .and_then(|d| start.checked_add(d))
            == Some(t);
        repeat &= first.map(f32::to_bits) == to_array(v).map(f32::to_bits);
    }

    out.push(kind | (UNIFORM * u8::from(uniform)) | (REPEAT * u8::from(repeat)));
    out.extend_from_slice(&(joint as u32).to_le_bytes());
    out.extend_from_slice(&fps.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    if uniform {
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&stride.to_le_bytes());
    }
    for (i, &(t, v)) in keys.iter().enumerate() {
        if !uniform {
            out.extend_from_slice(&t.to_le_bytes());
        }
        if !repeat || i == 0 {
            for f in to_array(v) {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Encodes a native `FPPOSE01` `.fpclip.fp` packet bound to `fpclip_index` via CRC-32.
fn encode_fppose01_packet(
    fpclip_index: &[u8],
    joints: &[OrderedJoint],
    clip: &CookedClip,
) -> Result<Vec<u8>, FernbankCookError> {
    let mut out = vec![0u8; 16];
    out.extend_from_slice(&clip.duration.to_le_bytes());
    out.extend_from_slice(&(joints.len() as u32).to_le_bytes());

    for j in joints {
        out.extend_from_slice(&j.parent.to_le_bytes());
        for f in j.rest_rot.to_array() {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in j.rest_trans.to_array() {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in j.rest_scale.to_array() {
            out.extend_from_slice(&f.to_le_bytes());
        }
        let name_bytes = j.name.as_bytes();
        out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(name_bytes);
    }

    out.extend_from_slice(&(clip.tracks.len() as u32).to_le_bytes());
    for track in &clip.tracks {
        match track {
            CookedTrack::Translation { joint, keys } => {
                encode_fppose01_track(&mut out, 0, *joint, clip.fps, keys, |v| v.to_array())?;
            }
            CookedTrack::Rotation { joint, keys } => {
                encode_fppose01_track(&mut out, 1, *joint, clip.fps, keys, |q| q.to_array())?;
            }
            CookedTrack::Scale { joint, keys } => {
                encode_fppose01_track(&mut out, 2, *joint, clip.fps, keys, |v| v.to_array())?;
            }
        }
    }

    let payload_crc = crc32_ieee(&out[16..]);
    let index_crc = crc32_ieee(fpclip_index);
    out[..8].copy_from_slice(FPPOSE01_MAGIC);
    out[8..12].copy_from_slice(&index_crc.to_le_bytes());
    out[12..16].copy_from_slice(&payload_crc.to_le_bytes());
    Ok(out)
}

/// Decodes and strictly validates a native `FPPOSE01` `.fpclip.fp` packet against `fpclip_index`
/// using the exact rules of `foreplay-core::mounted_motion::MountedMotion::from_cooked`.
pub fn decode_and_verify_fppose01(
    fpclip_index: &[u8],
    packet: &[u8],
) -> Result<Fppose01Summary, FernbankCookError> {
    const UNIFORM: u8 = 4;
    const REPEAT: u8 = 8;

    let mut cursor = packet;
    let mut take = |n: usize| -> Result<&[u8], FernbankCookError> {
        let (head, tail) = cursor
            .split_at_checked(n)
            .ok_or_else(|| FernbankCookError::InvalidClip("truncated FPPOSE01 packet".into()))?;
        cursor = tail;
        Ok(head)
    };
    let read_u32 = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let read_f32 = |b: &[u8]| f32::from_bits(read_u32(b));

    if take(8)? != FPPOSE01_MAGIC {
        return Err(FernbankCookError::InvalidClip(
            "expected FPPOSE01 magic".into(),
        ));
    }
    let expected_index_crc = read_u32(take(4)?);
    let expected_payload_crc = read_u32(take(4)?);
    if expected_index_crc != crc32_ieee(fpclip_index) {
        return Err(FernbankCookError::InvalidClip(
            "FPPOSE01 index CRC-32 mismatch".into(),
        ));
    }
    if expected_payload_crc != crc32_ieee(&packet[16..]) {
        return Err(FernbankCookError::InvalidClip(
            "FPPOSE01 payload CRC-32 mismatch".into(),
        ));
    }

    let dur_b = take(8)?;
    let duration = f64::from_le_bytes([
        dur_b[0], dur_b[1], dur_b[2], dur_b[3], dur_b[4], dur_b[5], dur_b[6], dur_b[7],
    ]);
    let n = read_u32(take(4)?) as usize;
    if !(1..=4096).contains(&n) || !(0.0..=36000.001).contains(&duration) || duration == 0.0 {
        return Err(FernbankCookError::InvalidClip(
            "invalid FPPOSE01 duration or joint count".into(),
        ));
    }

    let mut parents = Vec::with_capacity(n);
    let mut joint_names = Vec::with_capacity(n);
    for i in 0..n {
        let id = read_u32(take(4)?) as i32;
        let q = Quat::from_xyzw(
            read_f32(take(4)?),
            read_f32(take(4)?),
            read_f32(take(4)?),
            read_f32(take(4)?),
        );
        if id >= i as i32 || id < if i == 0 { -1 } else { 0 } || !q.is_normalized() {
            return Err(FernbankCookError::InvalidClip(format!(
                "invalid FPPOSE01 joint {i}"
            )));
        }
        let _trans = [read_f32(take(4)?), read_f32(take(4)?), read_f32(take(4)?)];
        let _scale = [read_f32(take(4)?), read_f32(take(4)?), read_f32(take(4)?)];
        let name_len = read_u32(take(4)?) as usize;
        if !(1..=65535).contains(&name_len) {
            return Err(FernbankCookError::InvalidClip(
                "invalid joint name length".into(),
            ));
        }
        let name = std::str::from_utf8(take(name_len)?)
            .map_err(|e| FernbankCookError::InvalidClip(e.to_string()))?
            .to_owned();
        parents.push(id);
        joint_names.push(name);
    }

    let channels = read_u32(take(4)?) as usize;
    if channels > n * 3 {
        return Err(FernbankCookError::InvalidClip(
            "FPPOSE01 track count exceeds 3 * joints".into(),
        ));
    }
    let mut seen = BTreeSet::new();
    for _ in 0..channels {
        let flags = take(1)?[0];
        let joint = read_u32(take(4)?) as usize;
        let num = read_u32(take(4)?);
        let den = read_u32(take(4)?);
        let count = read_u32(take(4)?) as usize;
        let kind = flags & 3;
        if flags > 15 || kind > 2 || joint >= n || num == 0 || den == 0 || count == 0 {
            return Err(FernbankCookError::InvalidClip(
                "invalid FPPOSE01 track header".into(),
            ));
        }
        if !seen.insert((joint, kind)) {
            return Err(FernbankCookError::InvalidClip(
                "duplicate (joint, kind) track in FPPOSE01".into(),
            ));
        }
        let grid = if flags & UNIFORM != 0 {
            let start = read_u32(take(4)?);
            let step = read_u32(take(4)?);
            if step == 0 {
                return Err(FernbankCookError::InvalidClip("zero uniform stride".into()));
            }
            Some((start, step))
        } else {
            None
        };
        let mut prev_tick: Option<u32> = None;
        for i in 0..count {
            let tick = match grid {
                Some((start, step)) => start + step * i as u32,
                None => read_u32(take(4)?),
            };
            if prev_tick.is_some_and(|p| p >= tick) {
                return Err(FernbankCookError::InvalidClip(
                    "non-increasing tick in FPPOSE01".into(),
                ));
            }
            let sec = f64::from(tick) * f64::from(den) / f64::from(num);
            if sec > duration + 1e-10 * duration {
                return Err(FernbankCookError::InvalidClip(
                    "tick exceeds clip duration in FPPOSE01".into(),
                ));
            }
            prev_tick = Some(tick);
            if (flags & REPEAT) == 0 || i == 0 {
                let floats = if kind == 1 { 4 } else { 3 };
                let mut vals = [0.0f32; 4];
                for slot in vals.iter_mut().take(floats) {
                    *slot = read_f32(take(4)?);
                    if !slot.is_finite() {
                        return Err(FernbankCookError::InvalidClip(
                            "non-finite keyframe value in FPPOSE01".into(),
                        ));
                    }
                }
                if kind == 1 {
                    let q = Quat::from_array(vals);
                    if q.length_squared() < 1e-12 {
                        return Err(FernbankCookError::InvalidClip(
                            "zero quaternion in FPPOSE01".into(),
                        ));
                    }
                }
            }
        }
    }

    if !cursor.is_empty() {
        return Err(FernbankCookError::InvalidClip(format!(
            "{} trailing bytes at end of FPPOSE01",
            cursor.len()
        )));
    }

    Ok(Fppose01Summary {
        joint_count: n,
        joint_names,
        parents,
        duration,
        track_count: channels,
    })
}

/// Builds the complete Fernbank resident clip suite (`idle` + all 14 `FERNBANK_RESIDENT_POSE_ROLES`)
/// onto the exact sorted Mixamo skeleton of `asset`.
fn build_resident_clips(
    asset: &LoadedGlbAsset,
    joints: &[OrderedJoint],
    ancestor: AncestorTransform,
    ground_shift_y: f32,
) -> Vec<CookedClip> {
    let find_glb_clip = |needle: &str| {
        asset
            .animations
            .iter()
            .find(|c| c.name.to_ascii_lowercase().contains(needle))
    };

    let mut out = Vec::with_capacity(1 + FERNBANK_RESIDENT_POSE_ROLES.len());
    out.push(synthesize_procedural_clip(
        joints,
        "idle",
        FERNBANK_CLIP_FPS,
    ));

    for &role in &FERNBANK_RESIDENT_POSE_ROLES {
        let clip = match role {
            "walk" => find_glb_clip("walk")
                .map(|c| {
                    extract_glb_clip_onto_skeleton(
                        c,
                        joints,
                        ancestor,
                        ground_shift_y,
                        "walk",
                        FERNBANK_CLIP_FPS,
                    )
                })
                .unwrap_or_else(|| synthesize_procedural_clip(joints, "walk", FERNBANK_CLIP_FPS)),
            "run" => find_glb_clip("run")
                .map(|c| {
                    extract_glb_clip_onto_skeleton(
                        c,
                        joints,
                        ancestor,
                        ground_shift_y,
                        "run",
                        FERNBANK_CLIP_FPS,
                    )
                })
                .unwrap_or_else(|| synthesize_procedural_clip(joints, "run", FERNBANK_CLIP_FPS)),
            _ => synthesize_procedural_clip(joints, role, FERNBANK_CLIP_FPS),
        };
        out.push(clip);
    }

    out
}

/// Cooks a Fernbank wooden mannequin `.glb` into `out_dir` (e.g. `port_mounts/fernbank/`),
/// writing `motion/fernbank_mannequin.fpa`, `motion/2855.json`–`2858.json`,
/// `materials/900001_albedo.png`, `materials/materials.json`, and `fernbank_overrides.json`.
pub fn cook_fernbank_mannequin_glb(
    glb_path: &Path,
    out_dir: &Path,
    config: &FernbankCookConfig,
) -> Result<FernbankCookReport, FernbankCookError> {
    let glb_bytes = std::fs::read(glb_path).map_err(|source| FernbankCookError::Io {
        path: glb_path.to_path_buf(),
        source,
    })?;
    let input_glb_sha256 = sha256_hex(&glb_bytes);
    if let Some(expected) = &config.expected_sha256
        && !input_glb_sha256.eq_ignore_ascii_case(expected)
    {
        return Err(FernbankCookError::Sha256Mismatch {
            expected: expected.clone(),
            actual: input_glb_sha256,
        });
    }

    let asset = load_glb_or_gltf_bytes(&glb_bytes)?;
    let (mesh_idx, skin_idx) = asset
        .nodes
        .iter()
        .find_map(|n| match (n.mesh_index, n.skin_index) {
            (Some(m), Some(s)) => Some((m, s)),
            _ => None,
        })
        .ok_or_else(|| {
            FernbankCookError::MissingData("no skinned mesh node found in GLB".into())
        })?;
    let ground_shift_y = asset
        .meshes
        .get(mesh_idx)
        .and_then(|m| m.primitives.first())
        .map(|p| compute_ground_shift_y(&p.positions))
        .unwrap_or(0.0);
    let (ordered_joints, _, ancestor) = build_ordered_joints(&asset, skin_idx, ground_shift_y)?;
    let fpa_bytes = encode_glb_to_fpskin01(&asset, config.material_id)?;
    let summary = decode_and_verify_fpskin01(&fpa_bytes)?;
    let fpa_sha256 = sha256_hex(&fpa_bytes);

    let motion_dir = out_dir.join("motion");
    let native_dir = motion_dir.join("native");
    let materials_dir = out_dir.join("materials");
    std::fs::create_dir_all(&native_dir).map_err(|source| FernbankCookError::Io {
        path: native_dir.clone(),
        source,
    })?;
    std::fs::create_dir_all(&materials_dir).map_err(|source| FernbankCookError::Io {
        path: materials_dir.clone(),
        source,
    })?;

    // 1. Write cooked FPSKIN01 `.fpa`
    let fpa_path = motion_dir.join(&config.fpa_filename);
    std::fs::write(&fpa_path, &fpa_bytes).map_err(|source| FernbankCookError::Io {
        path: fpa_path.clone(),
        source,
    })?;

    // 2. Extract embedded PNG albedo (if present) and write `materials/materials.json`
    let embedded_png = extract_embedded_png_from_glb(&glb_bytes)?;
    let (albedo_png_path, albedo_png_bytes, albedo_png_name) = if let Some(png) = embedded_png {
        let filename = format!("{}_albedo.png", config.material_id);
        let path = materials_dir.join(&filename);
        std::fs::write(&path, &png).map_err(|source| FernbankCookError::Io {
            path: path.clone(),
            source,
        })?;
        (Some(path), png.len(), Some(filename))
    } else {
        (None, 0, None)
    };

    let glb_mat = asset.materials.first();
    // glTF 2.0 defaults omitted `metallicFactor` and `roughnessFactor` to 1.0; for a wooden
    // mannequin without a metallic-roughness texture, map that default sentinel to dielectric wood.
    let (metallic, roughness) = match glb_mat {
        Some(m)
            if (m.metallic_factor - 1.0).abs() < 1e-3
                && (m.roughness_factor - 1.0).abs() < 1e-3 =>
        {
            (0.0, 0.65)
        }
        Some(m) => (
            m.metallic_factor.clamp(0.0, 1.0),
            m.roughness_factor.clamp(0.0, 1.0),
        ),
        None => (0.0, 0.65),
    };
    // Use warm wooden-mannequin tint when GLB baseColorFactor is pure white (driven by texture),
    // or preserve an explicit non-white tint.
    let tint = glb_mat
        .map(|m| {
            let [r, g, b, _] = m.base_color_factor;
            if (r - 1.0).abs() < 1e-3 && (g - 1.0).abs() < 1e-3 && (b - 1.0).abs() < 1e-3 {
                [0.76, 0.58, 0.40]
            } else {
                [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
            }
        })
        .unwrap_or([0.76, 0.58, 0.40]);

    let mut materials_map = BTreeMap::new();
    materials_map.insert(
        config.material_id,
        FernbankMaterialEntry {
            masked: false,
            metallic,
            roughness,
            tint,
            albedo_png: albedo_png_name,
        },
    );
    let materials_json_path = materials_dir.join("materials.json");
    let materials_json = serde_json::to_vec_pretty(&materials_map)?;
    std::fs::write(&materials_json_path, materials_json).map_err(|source| {
        FernbankCookError::Io {
            path: materials_json_path.clone(),
            source,
        }
    })?;

    // 3. Cook all resident animation roles (`idle` + 14 pose roles) into `FPMOUNT1` `.fpclip`
    //    and native `FPPOSE01` `.fpclip.fp` packets onto the exact 25-joint (`root` + 24 Mixamo) skeleton.
    let cooked_clips = build_resident_clips(&asset, &ordered_joints, ancestor, ground_shift_y);
    let mut fpclip_paths = Vec::with_capacity(cooked_clips.len());
    let mut native_fp_paths = Vec::with_capacity(cooked_clips.len());
    let mut clip_meta_by_role = BTreeMap::new();
    let mut report_clips = Vec::with_capacity(cooked_clips.len());

    let expected_parents: Vec<i32> = ordered_joints.iter().map(|j| j.parent).collect();
    for clip in &cooked_clips {
        let fpclip_bytes = encode_fpmount1_fpclip(&ordered_joints, clip.duration)?;
        let fpclip_summary = decode_and_verify_fpmount1(&fpclip_bytes)?;
        if fpclip_summary.joint_names != summary.joint_names
            || fpclip_summary.parents != expected_parents
        {
            return Err(FernbankCookError::InvalidClip(format!(
                "FPMOUNT1 hierarchy mismatch for role {}",
                clip.role
            )));
        }

        let fppose_bytes = encode_fppose01_packet(&fpclip_bytes, &ordered_joints, clip)?;
        let fppose_summary = decode_and_verify_fppose01(&fpclip_bytes, &fppose_bytes)?;
        if fppose_summary.joint_names != summary.joint_names
            || fppose_summary.parents != expected_parents
        {
            return Err(FernbankCookError::InvalidClip(format!(
                "FPPOSE01 hierarchy mismatch for role {}",
                clip.role
            )));
        }

        let fpclip_path = motion_dir.join(&clip.index_filename);
        std::fs::write(&fpclip_path, &fpclip_bytes).map_err(|source| FernbankCookError::Io {
            path: fpclip_path.clone(),
            source,
        })?;
        fpclip_paths.push(fpclip_path);

        let native_fp_path = native_dir.join(format!("{}.fp", clip.index_filename));
        std::fs::write(&native_fp_path, &fppose_bytes).map_err(|source| FernbankCookError::Io {
            path: native_fp_path.clone(),
            source,
        })?;
        native_fp_paths.push(native_fp_path);

        let meta = CookedClipMetadata {
            name: clip.role.clone(),
            index: clip.index_filename.clone(),
            duration: clip.duration,
            joints: ordered_joints.len(),
            layout: "FPMOUNT1".to_owned(),
            root_motion: false,
            track_count: clip.tracks.len(),
        };
        report_clips.push(meta.clone());
        clip_meta_by_role.insert(clip.role.clone(), meta);
    }

    let idle_meta = clip_meta_by_role
        .get("idle")
        .cloned()
        .ok_or_else(|| FernbankCookError::InvalidClip("missing idle clip".into()))?;
    let base_clips = vec![idle_meta.clone(), idle_meta.clone(), idle_meta];

    let mut poses = BTreeMap::new();
    for &role in &FERNBANK_RESIDENT_POSE_ROLES {
        let meta = clip_meta_by_role
            .get(role)
            .cloned()
            .ok_or_else(|| FernbankCookError::InvalidClip(format!("missing pose role {role}")))?;
        poses.insert(role.to_owned(), meta);
    }

    // 4. Write body descriptors (`2855.json`–`2858.json`) and `fernbank_overrides.json`
    let mut manifest = FernbankOverrideManifest::default();
    let mut body_json_paths = Vec::with_capacity(config.body_ids.len());

    for body_id in &config.body_ids {
        let json_filename = format!("{body_id}.json");
        let descriptor = FernbankBodyDescriptor {
            asset_id: "F-01".to_owned(),
            body_id: body_id.clone(),
            rig_dialect: "Mixamo".to_owned(),
            source_glb_sha256: input_glb_sha256.clone(),
            fpa_sha256: fpa_sha256.clone(),
            joints: summary.joint_count,
            joint_names: summary.joint_names.clone(),
            vertices: summary.vertex_count,
            triangles: summary.triangle_count,
            materials: summary.material_ids.clone(),
            aabb_min: summary.aabb_min,
            aabb_max: summary.aabb_max,
            height_meters: summary.height_meters,
            clips: base_clips.clone(),
            poses: poses.clone(),
        };
        let body_json_path = motion_dir.join(&json_filename);
        let body_json = serde_json::to_vec_pretty(&descriptor)?;
        std::fs::write(&body_json_path, body_json).map_err(|source| FernbankCookError::Io {
            path: body_json_path.clone(),
            source,
        })?;
        body_json_paths.push(body_json_path);

        manifest.bodies.insert(
            body_id.clone(),
            FernbankBodyOverride {
                fpa: config.fpa_filename.clone(),
                json: json_filename,
                motion_root: Some("motion".to_owned()),
                native_root: Some("motion/native".to_owned()),
                materials_dir: Some("materials".to_owned()),
                sha256: Some(fpa_sha256.clone()),
            },
        );
    }

    let manifest_path = out_dir.join("fernbank_overrides.json");
    let manifest_json = serde_json::to_vec_pretty(&manifest)?;
    std::fs::write(&manifest_path, manifest_json).map_err(|source| FernbankCookError::Io {
        path: manifest_path.clone(),
        source,
    })?;

    Ok(FernbankCookReport {
        input_glb_bytes: glb_bytes.len(),
        input_glb_sha256,
        fpa_path,
        fpa_bytes: fpa_bytes.len(),
        fpa_sha256,
        albedo_png_path,
        albedo_png_bytes,
        materials_json_path,
        manifest_path,
        body_json_paths,
        fpclip_paths,
        native_fp_paths,
        clips: report_clips,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::{
        GlbAlphaMode, GlbMaterial, GlbMesh, GlbNode, GlbPrimitive, GlbScene, GlbSkin,
    };

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    fn crc32_ref(bytes: &[u8]) -> u32 {
        const TABLE: [u32; 256] = {
            let mut t = [0u32; 256];
            let mut i = 0usize;
            while i < 256 {
                let mut x = i as u32;
                let mut b = 0;
                while b < 8 {
                    x = (x >> 1) ^ if x & 1 == 1 { 0xedb8_8320 } else { 0 };
                    b += 1;
                }
                t[i] = x;
                i += 1;
            }
            t
        };
        !bytes.iter().fold(!0_u32, |acc, &b| {
            (acc >> 8) ^ TABLE[((acc as u8) ^ b) as usize]
        })
    }

    fn sha256_ref(data: &[u8]) -> [u8; 32] {
        const K: [u32; 64] = [
            0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
            0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
            0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
            0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
            0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
            0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
            0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
            0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
            0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
            0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
            0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
            0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
            0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
            0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
            0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
            0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
        ];
        let mut h = [
            0x6a09_e667u32, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
            0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
        ];
        let bit_len = (data.len() as u64).wrapping_mul(8);
        let mut padded = Vec::with_capacity(data.len() + 72);
        padded.extend_from_slice(data);
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in padded.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, word) in chunk.chunks_exact(4).enumerate() {
                w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);
                hh = g; g = f; f = e; e = d.wrapping_add(temp1); d = c; c = b; b = a; a = temp1.wrapping_add(temp2);
            }
            h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b); h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f); h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
        }
        let mut out = [0u8; 32];
        for (dst, word) in out.chunks_exact_mut(4).zip(h) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    #[test]
    fn slice8_crc32_and_streaming_sha256_match_reference() {
        let data: Vec<u8> = (0..65_600usize).map(|i| (i.wrapping_mul(131) ^ (i >> 5)) as u8).collect();
        for len in 0..=130 {
            assert_eq!(crc32_ieee(&data[..len]), crc32_ref(&data[..len]), "crc32 len={len}");
        }
        assert_eq!(crc32_ieee(&data), crc32_ref(&data));
        for len in [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 1024, 65_537] {
            assert_eq!(sha256_bytes(&data[..len]), sha256_ref(&data[..len]), "sha256 len={len}");
        }
    }

    #[test]
    fn inverse_joint_transform_round_trips_accurately() {
        let cases = [
            (
                Vec3::ONE,
                Quat::IDENTITY,
                Vec3::new(0.01467, 0.92922, 0.01733),
            ),
            (
                Vec3::new(1.0, 1.0, 1.0),
                Quat::from_euler(bevy_math::EulerRot::YXZ, 0.45, -0.32, 0.81),
                Vec3::new(-0.18, 0.41, -0.05),
            ),
            (
                Vec3::new(1.05, 0.95, 1.02),
                Quat::from_xyzw(0.507, 0.513, -0.516, 0.460).normalize(),
                Vec3::new(0.08, -0.085, -0.015),
            ),
        ];

        for (scale, rot, trans) in cases {
            let expected = Mat4::from_scale_rotation_translation(scale, rot, trans);
            let encoded = encode_joint_mat4(expected).expect("encode joint mat4");
            let decoded = decode_joint_trs(encoded).expect("decode joint trs");
            for col in 0..4 {
                let diff = (expected.col(col) - decoded.col(col)).abs().max_element();
                assert!(
                    diff < 1e-4,
                    "column {col} mismatch: expected {:?}, decoded {:?}, diff={diff}",
                    expected.col(col),
                    decoded.col(col)
                );
            }
        }
    }

    #[test]
    fn position_and_normal_ue_cm_round_trip() {
        let p = Vec3::new(-0.28, 1.70, 0.13);
        let p_rt = decode_position_ue_cm(encode_position_ue_cm(p));
        assert!((p - p_rt).length() < 1e-5);

        let n = Vec3::new(0.3, 0.8, -0.5).normalize();
        let n_rt = decode_normal_ue(encode_normal_ue(n));
        assert!((n - n_rt).length() < 1e-5);
    }

    #[test]
    fn skin_weights_always_sum_to_65535() {
        let test_weights = [
            [1.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.7123, 0.1945, 0.0811, 0.0121],
            [f32::NAN, -0.5, 0.2, 0.8],
        ];
        for w in test_weights {
            let packed = pack_skin_weights_65535([0, 3, 7, 23], w, 24);
            let sum: u32 = packed.iter().map(|x| x & 65535).sum();
            assert_eq!(sum, 65535, "weights {w:?} summed to {sum}");
            assert!(packed.iter().all(|x| (x >> 16) < 24));
            assert_eq!(&packed[4..], &[0, 0, 0, 0]);
        }
    }

    #[test]
    fn fpskin01_round_trip_header_vertices_and_weights() {
        let asset = LoadedGlbAsset {
            default_scene: Some(0),
            scenes: vec![GlbScene {
                name: Some("Scene".into()),
                root_nodes: vec![3],
            }],
            nodes: vec![
                // Node 0: child bone (Head)
                GlbNode {
                    index: 0,
                    name: Some("mixamorig:Head".into()),
                    parent: Some(1),
                    children: vec![],
                    translation: [0.0, 80.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
                // Node 1: root bone (Hips)
                GlbNode {
                    index: 1,
                    name: Some("mixamorig:Hips".into()),
                    parent: Some(3),
                    children: vec![0],
                    translation: [0.0, 90.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
                // Node 2: skinned mesh
                GlbNode {
                    index: 2,
                    name: Some("char1".into()),
                    parent: Some(3),
                    children: vec![],
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: Some(0),
                    skin_index: Some(0),
                    camera_index: None,
                },
                // Node 3: Armature with 0.01 cm->m scale
                GlbNode {
                    index: 3,
                    name: Some("Armature".into()),
                    parent: None,
                    children: vec![1, 2],
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [0.01, 0.01, 0.01],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
            ],
            meshes: vec![GlbMesh {
                name: Some("char1".into()),
                primitives: vec![GlbPrimitive {
                    material_index: Some(0),
                    mode: GlbPrimitiveMode::Triangles,
                    positions: vec![[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 1.70, 0.0]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                    tangents: vec![],
                    // Deliberately reversed order in skin.joints to verify topological remap!
                    joints_0: vec![[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]],
                    weights_0: vec![
                        [0.7, 0.3, 0.0, 0.0],
                        [0.5, 0.5, 0.0, 0.0],
                        [0.8, 0.2, 0.0, 0.0],
                    ],
                    indices: Some(vec![0, 1, 2]),
                }],
            }],
            materials: vec![GlbMaterial {
                name: Some("Material_1".into()),
                base_color_factor: [1.0, 1.0, 1.0, 1.0],
                metallic_factor: 0.0,
                roughness_factor: 0.6,
                emissive_factor: [0.0, 0.0, 0.0],
                alpha_mode: GlbAlphaMode::Opaque,
                double_sided: true,
                unlit: false,
            }],
            skins: vec![GlbSkin {
                name: Some("Armature".into()),
                skeleton_root: Some(1),
                // Child listed before parent to verify topological sort!
                joints: vec![0, 1],
                inverse_bind_matrices: vec![],
            }],
            animations: vec![],
        };

        let bytes = encode_glb_to_fpskin01(&asset, FERNBANK_MANNEQUIN_MATERIAL_ID)
            .expect("encode FPSKIN01");
        let summary = decode_and_verify_fpskin01(&bytes).expect("verify FPSKIN01");
        assert_eq!(summary.joint_count, 3);
        assert_eq!(
            summary.joint_names,
            vec!["root", "mixamorig:Hips", "mixamorig:Head"]
        );
        assert_eq!(summary.vertex_count, 3);
        assert_eq!(summary.triangle_count, 1);
        assert_eq!(summary.material_ids, vec![FERNBANK_MANNEQUIN_MATERIAL_ID]);
        assert!((summary.height_meters - 1.70).abs() < 1e-4);
        assert!(summary.aabb_min[1].abs() < 1e-4);
        assert!(summary.min_bind_det_abs > 0.99);
    }

    #[test]
    fn fernbank_override_manifest_serialization_matches_player_schema() {
        let mut manifest = FernbankOverrideManifest::default();
        for body_id in FERNBANK_RESIDENT_BODY_IDS {
            manifest.bodies.insert(
                body_id.to_owned(),
                FernbankBodyOverride {
                    fpa: DEFAULT_MANNEQUIN_FPA_NAME.to_owned(),
                    json: format!("{body_id}.json"),
                    motion_root: Some("motion".to_owned()),
                    native_root: Some("motion/native".to_owned()),
                    materials_dir: Some("materials".to_owned()),
                    sha256: Some("0".repeat(64)),
                },
            );
        }

        let json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
        let parsed: FernbankOverrideManifest =
            serde_json::from_str(&json).expect("deserialize manifest");
        assert_eq!(parsed, manifest);
        assert_eq!(parsed.bodies.len(), 4);
        for body_id in FERNBANK_RESIDENT_BODY_IDS {
            let entry = parsed.bodies.get(body_id).expect("body present");
            assert_eq!(entry.fpa, DEFAULT_MANNEQUIN_FPA_NAME);
            assert_eq!(entry.json, format!("{body_id}.json"));
            assert_eq!(entry.motion_root.as_deref(), Some("motion"));
            assert_eq!(entry.native_root.as_deref(), Some("motion/native"));
            assert_eq!(entry.materials_dir.as_deref(), Some("materials"));
        }
    }

    #[test]
    fn fpmount1_and_fppose01_round_trip_with_identical_joint_hierarchy() {
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);

        let asset = LoadedGlbAsset {
            default_scene: Some(0),
            scenes: vec![GlbScene {
                name: Some("Scene".into()),
                root_nodes: vec![3],
            }],
            nodes: vec![
                GlbNode {
                    index: 0,
                    name: Some("mixamorig:Head".into()),
                    parent: Some(1),
                    children: vec![],
                    translation: [0.0, 80.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
                GlbNode {
                    index: 1,
                    name: Some("mixamorig:Hips".into()),
                    parent: Some(3),
                    children: vec![0],
                    translation: [0.0, 90.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
                GlbNode {
                    index: 2,
                    name: Some("char1".into()),
                    parent: Some(3),
                    children: vec![],
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: Some(0),
                    skin_index: Some(0),
                    camera_index: None,
                },
                GlbNode {
                    index: 3,
                    name: Some("Armature".into()),
                    parent: None,
                    children: vec![1, 2],
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [0.01, 0.01, 0.01],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
            ],
            meshes: vec![GlbMesh {
                name: Some("char1".into()),
                primitives: vec![GlbPrimitive {
                    material_index: Some(0),
                    mode: GlbPrimitiveMode::Triangles,
                    positions: vec![[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 1.70, 0.0]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                    tangents: vec![],
                    joints_0: vec![[1, 0, 0, 0]; 3],
                    weights_0: vec![[1.0, 0.0, 0.0, 0.0]; 3],
                    indices: Some(vec![0, 1, 2]),
                }],
            }],
            materials: vec![GlbMaterial {
                name: Some("Material_1".into()),
                base_color_factor: [1.0, 1.0, 1.0, 1.0],
                metallic_factor: 0.0,
                roughness_factor: 0.65,
                emissive_factor: [0.0, 0.0, 0.0],
                alpha_mode: GlbAlphaMode::Opaque,
                double_sided: true,
                unlit: false,
            }],
            skins: vec![GlbSkin {
                name: Some("Armature".into()),
                skeleton_root: Some(1),
                joints: vec![0, 1],
                inverse_bind_matrices: vec![],
            }],
            animations: vec![
                GlbAnimationClip {
                    name: "Walking".into(),
                    duration: 1.0,
                    tracks: vec![crate::glb::GlbAnimationTrack {
                        target_node: 1,
                        property: GlbAnimationProperty::Translation,
                        interpolation: GlbInterpolation::Linear,
                        timestamps: vec![0.0, 0.5, 1.0],
                        values: GlbTrackValues::Translations(vec![
                            [0.0, 90.0, 0.0],
                            [0.0, 93.0, 0.0],
                            [0.0, 90.0, 0.0],
                        ]),
                    }],
                },
                GlbAnimationClip {
                    name: "Running".into(),
                    duration: 0.6,
                    tracks: vec![crate::glb::GlbAnimationTrack {
                        target_node: 0,
                        property: GlbAnimationProperty::Rotation,
                        interpolation: GlbInterpolation::Linear,
                        timestamps: vec![0.0, 0.3, 0.6],
                        values: GlbTrackValues::Rotations(vec![
                            [0.0, 0.0, 0.0, 1.0],
                            [0.0, 0.1, 0.0, 0.9949874],
                            [0.0, 0.0, 0.0, 1.0],
                        ]),
                    }],
                },
            ],
        };

        let fpa = encode_glb_to_fpskin01(&asset, FERNBANK_MANNEQUIN_MATERIAL_ID)
            .expect("encode FPSKIN01");
        let fpa_summary = decode_and_verify_fpskin01(&fpa).expect("verify FPSKIN01");
        let (ordered_joints, _, ancestor) = build_ordered_joints(&asset, 0, 0.0).expect("joints");
        let expected_parents: Vec<i32> = ordered_joints.iter().map(|j| j.parent).collect();

        let clips = build_resident_clips(&asset, &ordered_joints, ancestor, 0.0);
        assert_eq!(clips.len(), 1 + FERNBANK_RESIDENT_POSE_ROLES.len());
        assert_eq!(clips[0].role, "idle");

        for clip in &clips {
            let fpclip =
                encode_fpmount1_fpclip(&ordered_joints, clip.duration).expect("encode FPMOUNT1");
            let fpclip_sum = decode_and_verify_fpmount1(&fpclip).expect("verify FPMOUNT1");
            assert_eq!(fpclip_sum.joint_names, fpa_summary.joint_names);
            assert_eq!(fpclip_sum.parents, expected_parents);

            let packet =
                encode_fppose01_packet(&fpclip, &ordered_joints, clip).expect("encode FPPOSE01");
            let packet_sum = decode_and_verify_fppose01(&fpclip, &packet).expect("verify FPPOSE01");
            assert_eq!(packet_sum.joint_names, fpa_summary.joint_names);
            assert_eq!(packet_sum.parents, expected_parents);
            assert!(packet_sum.track_count > 0);

            // Corruption detection: flip a payload byte and verify CRC rejects it.
            let mut corrupted = packet.clone();
            corrupted[20] ^= 0x01;
            assert!(decode_and_verify_fppose01(&fpclip, &corrupted).is_err());
        }
    }

    #[test]
    fn mixamo_yaw_alignment_and_ground_contact_match_hyper_manny() {
        // Synthetic Mixamo character floating +0.95m above ground with +Z toes, +X left, -X right.
        let float_offset = 0.95_f32;
        let asset = LoadedGlbAsset {
            default_scene: Some(0),
            scenes: vec![GlbScene {
                name: Some("Scene".into()),
                root_nodes: vec![3],
            }],
            nodes: vec![
                GlbNode {
                    index: 0,
                    name: Some("mixamorig:LeftToeBase".into()),
                    parent: Some(1),
                    children: vec![],
                    // In Mixamo cm: left (+12 cm X), down (-90 cm Y), forward (+14 cm Z).
                    translation: [12.0, -90.0, 14.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
                GlbNode {
                    index: 1,
                    name: Some("mixamorig:Hips".into()),
                    parent: Some(3),
                    children: vec![0],
                    // Floating +0.95m above normal 0.90m hip height -> 185 cm.
                    translation: [0.0, 90.0 + float_offset * 100.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
                GlbNode {
                    index: 2,
                    name: Some("char1".into()),
                    parent: Some(3),
                    children: vec![],
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: Some(0),
                    skin_index: Some(0),
                    camera_index: None,
                },
                GlbNode {
                    index: 3,
                    name: Some("Armature".into()),
                    parent: None,
                    children: vec![1, 2],
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [0.01, 0.01, 0.01],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
            ],
            meshes: vec![GlbMesh {
                name: Some("char1".into()),
                primitives: vec![GlbPrimitive {
                    material_index: Some(0),
                    mode: GlbPrimitiveMode::Triangles,
                    // Left shoulder (+0.30 X), Right shoulder (-0.30 X), Toe tip (+0.15 Z, min_y = float_offset).
                    positions: vec![
                        [0.30, 1.40 + float_offset, 0.0],
                        [-0.30, 1.40 + float_offset, 0.0],
                        [0.0, float_offset, 0.15],
                    ],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    uvs: vec![[0.0, 0.0]; 3],
                    tangents: vec![],
                    joints_0: vec![[1, 0, 0, 0]; 3],
                    weights_0: vec![[1.0, 0.0, 0.0, 0.0]; 3],
                    indices: Some(vec![0, 1, 2]),
                }],
            }],
            materials: vec![],
            skins: vec![GlbSkin {
                name: Some("Armature".into()),
                skeleton_root: Some(1),
                joints: vec![0, 1],
                inverse_bind_matrices: vec![],
            }],
            animations: vec![GlbAnimationClip {
                name: "Walking".into(),
                duration: 1.0,
                tracks: vec![crate::glb::GlbAnimationTrack {
                    target_node: 1,
                    property: GlbAnimationProperty::Translation,
                    interpolation: GlbInterpolation::Linear,
                    timestamps: vec![0.0, 0.5, 1.0],
                    values: GlbTrackValues::Translations(vec![
                        [0.0, 90.0 + float_offset * 100.0, 5.0],
                        [0.0, 86.0 + float_offset * 100.0, 5.0],
                        [0.0, 90.0 + float_offset * 100.0, 5.0],
                    ]),
                }],
            }],
        };

        let fpa = encode_glb_to_fpskin01(&asset, FERNBANK_MANNEQUIN_MATERIAL_ID)
            .expect("encode aligned FPSKIN01");
        let summary = decode_and_verify_fpskin01(&fpa).expect("verify aligned FPSKIN01");

        // 1. Ground-plane foot contact: floating +0.95m offset must be eliminated (min_y == 0.0).
        assert!(
            summary.aabb_min[1].abs() < 0.02,
            "feet must sit on ground plane y=0, got aabb_min[1]={}",
            summary.aabb_min[1]
        );
        assert!(
            (summary.height_meters - 1.40).abs() < 1e-4,
            "height must be preserved, got {}",
            summary.height_meters
        );

        // 2. Forward-axis alignment: Mixamo +Z toe (0.15m) -> Hyper +X forward (+0.15m),
        //    and Mixamo +/-0.30m X shoulder width -> Hyper +/-0.30m Z width.
        assert!(
            (summary.aabb_max[0] - 0.15).abs() < 1e-4 && summary.aabb_min[0].abs() < 1e-4,
            "toes must point along +X forward, got x=[{}, {}]",
            summary.aabb_min[0],
            summary.aabb_max[0]
        );
        assert!(
            (summary.aabb_min[2] + 0.30).abs() < 1e-4 && (summary.aabb_max[2] - 0.30).abs() < 1e-4,
            "shoulder span must lie along Z (left=-Z, right=+Z), got z=[{}, {}]",
            summary.aabb_min[2],
            summary.aabb_max[2]
        );

        // 3. Synthetic `root` joint at index 0 with `mixamorig:Hips` at index 1 (parent 0),
        //    so `remove_root_motion = true` leaves hip vertical bob and rotation intact.
        let ground_shift_y = compute_ground_shift_y(&asset.meshes[0].primitives[0].positions);
        let (joints, _, ancestor) =
            build_ordered_joints(&asset, 0, ground_shift_y).expect("ordered joints");
        assert_eq!(joints[0].name, "root");
        assert_eq!(joints[0].parent, -1);
        assert!(joints[0].rest_trans.length() < 1e-6);
        assert_eq!(joints[1].name, "mixamorig:Hips");
        assert_eq!(joints[1].parent, 0);
        assert!(
            (joints[1].rest_trans.y - 0.90).abs() < 1e-4,
            "grounded hips height should be 0.90m, got {}",
            joints[1].rest_trans.y
        );

        // 4. World position of `LeftToeBase` (child of Hips) must point +X forward and -Z left.
        let hips_world = Mat4::from_scale_rotation_translation(
            joints[1].rest_scale,
            joints[1].rest_rot,
            joints[1].rest_trans,
        );
        let toe_local = Mat4::from_scale_rotation_translation(
            joints[2].rest_scale,
            joints[2].rest_rot,
            joints[2].rest_trans,
        );
        let toe_world = (hips_world * toe_local).w_axis.truncate();
        assert!(
            (toe_world.x - 0.14).abs() < 1e-4
                && toe_world.y.abs() < 1e-4
                && (toe_world.z + 0.12).abs() < 1e-4,
            "LeftToeBase world pos must be (+0.14 fwd, 0.0 ground, -0.12 left), got {toe_world:?}"
        );

        // 5. Walk animation track targets joint 1 (`mixamorig:Hips`, NOT joint 0 `root`)
        //    and has both yaw alignment (+Z -> +X) and ground shift (-0.95m) applied.
        let walk = extract_glb_clip_onto_skeleton(
            &asset.animations[0],
            &joints,
            ancestor,
            ground_shift_y,
            "walk",
            FERNBANK_CLIP_FPS,
        );
        let hips_track = walk.tracks.iter().find_map(|t| match t {
            CookedTrack::Translation { joint: 1, keys } => Some(keys),
            _ => None,
        });
        let keys = hips_track.expect("walk clip must animate joint 1 (mixamorig:Hips)");
        let first = keys[0].1;
        let mid = keys[keys.len() / 2].1;
        assert!(
            (first.x - 0.05).abs() < 1e-4 && (first.y - 0.90).abs() < 1e-4 && first.z.abs() < 1e-4,
            "walk hips key[0] should be (+0.05, 0.90, 0.0), got {first:?}"
        );
        assert!(
            (mid.y - 0.86).abs() < 1e-3,
            "walk hips mid-stride drop should reach ~0.86m, got {mid:?}"
        );
    }
}
