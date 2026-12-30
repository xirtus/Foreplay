// SPDX-License-Identifier: MPL-2.0
//! Cooked Botanical / Arbor Asset Bundles (`FPAB01`) for `foreplay-assets`.
//!
//! Packages `EigenFoliage` orthogonal basis + `8 B` quantized cluster weights,
//! `LightFieldKan2KiB` (`<= 2 KiB` `f16` Chebyshev-KAN weights), and `SoftwareOmm`
//! micro-triangle opacity bitmasks into a deterministic `FPAB01` binary stream
//! verified with IEEE CRC-32 and FIPS 180-4 SHA-256.
//!
//! Enforces Track F Fernbank disjoint material IDs (`>= 900_001`) and integrates
//! directly with [`crate::resource_loader::ResourceFormatLoader`] (`ResourcePayload::Custom`)
//! and [`crate::resource_loader::ResidencyBudget`].

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::fernbank_cook::{FERNBANK_MANNEQUIN_MATERIAL_ID, crc32_ieee, sha256_bytes, sha256_hex};
use crate::resource_loader::{
    ParsedResourceStage, ResourceFormatLoader, ResourceLoadError, ResourceLoader, ResourcePayload,
};

/// 6-byte magic header for cooked Foreplay Arbor bundles (`FPAB01`).
pub const ARBOR_PACK_MAGIC: &[u8; 6] = b"FPAB01";

/// Current binary format version for [`ArborCookedPack`].
pub const ARBOR_PACK_VERSION: u16 = 1;

/// Minimum allowed Track F Fernbank material ID (disjoint from all Hyper material IDs).
pub const FERNBANK_ARBOR_MATERIAL_ID_MIN: u32 = FERNBANK_MANNEQUIN_MATERIAL_ID; // 900_001

/// Default clean-room license metadata for cooked Arbor bundles.
pub const ARBOR_CLEAN_ROOM_LICENSE: &str = "MPL-2.0 (foreplay-assets)";

const HEADER_BYTES: usize = 48; // 6 magic + 2 ver + 4 crc + 4 len + 32 sha256
const MAX_PACK_VEC_LEN: usize = 8_388_608;
const MAX_PACK_STR_LEN: usize = 262_144;

const FORBIDDEN_TOKENS: [&str; 9] = [
    "ue-eula",
    "ue_eula",
    "unreal engine eula",
    "epic games eula",
    ".uasset",
    ".uexp",
    ".umap",
    "hyper-gamedev-suite",
    "port-archives",
];

/// Errors produced while cooking, verifying, or loading `FPAB01` Arbor packs.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ArborPackError {
    #[error("invalid FPAB01 magic header")]
    InvalidMagic,
    #[error("unsupported FPAB01 version {0} (expected {ARBOR_PACK_VERSION})")]
    UnsupportedVersion(u16),
    #[error("FPAB01 stream truncated or length mismatch: {0}")]
    LengthMismatch(String),
    #[error("FPAB01 CRC-32 mismatch: expected {expected:#010x}, got {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("FPAB01 SHA-256 verification failed: expected {expected}, got {actual}")]
    Sha256Mismatch { expected: String, actual: String },
    #[error(
        "Track F Fernbank material ID {0} violates disjoint ID floor (>= {FERNBANK_ARBOR_MATERIAL_ID_MIN})"
    )]
    InvalidFernbankMaterialId(u32),
    #[error("LightFieldKan2KiB weight payload {0} bytes exceeds 2048-byte budget")]
    KanBudgetExceeded(usize),
    #[error("invalid arbor pack data: {0}")]
    InvalidData(String),
}

/// 8-byte quantized `EigenFoliage` basis weight vector per world foliage cluster.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArborEigenFoliageWeight8 {
    pub weights: [i8; 8],
}

const _: () = assert!(std::mem::size_of::<ArborEigenFoliageWeight8>() == 8);

/// Instanced twig/leaf cluster stored via `8 B` eigen weights + rigid transform.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArborEigenFoliageInstance {
    pub weight8: ArborEigenFoliageWeight8,
    pub translation: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub uniform_scale: f32,
}

/// Cooked `EigenFoliage` orthogonal SVD basis pack + quantized instances.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ArborEigenFoliagePack {
    pub k: u32,
    pub feature_dim: u32,
    pub mean: Vec<f32>,
    pub basis_vectors: Vec<Vec<f32>>,
    pub weight_scales: Vec<f32>,
    pub singular_values: Vec<f32>,
    pub instances: Vec<ArborEigenFoliageInstance>,
}

impl ArborEigenFoliagePack {
    /// Approximate resident memory footprint in bytes.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let basis_floats: usize = self.basis_vectors.iter().map(Vec::len).sum();
        (self.mean.len() + basis_floats + self.weight_scales.len() + self.singular_values.len()) * 4
            + self.instances.len() * std::mem::size_of::<ArborEigenFoliageInstance>()
    }
}

/// Compact `<= 2 KiB` IEEE-754 `f16` Chebyshev-KAN weight blob for distant tree impostors.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ArborLightFieldKanBlob {
    pub weights_f16: Vec<u16>,
    /// `0` = FullSphere, `1` = UpperHemisphere (canonical Y-up octahedral ABI).
    pub projection_mode: u8,
    pub bounds_radius: f32,
    pub training_rmse: f32,
}

impl ArborLightFieldKanBlob {
    /// Byte size of the quantized `f16` weight payload (`<= 2048 B`).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.weights_f16.len() * std::mem::size_of::<u16>()
    }
}

/// 2-bit opacity micromap (OMM) state for software alpha-mask ray traversal.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SoftwareOmmState {
    Transparent = 0,
    Opaque = 1,
    UnknownAlphaTested = 2,
    SpecialOpaque = 3,
}

impl SoftwareOmmState {
    const fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0 => Self::Transparent,
            1 => Self::Opaque,
            2 => Self::UnknownAlphaTested,
            _ => Self::SpecialOpaque,
        }
    }
}

/// Packed software Opacity Micromap (OMM) bitmask blob for alpha-masked leaf/needle cards.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoftwareOmmBitmaskBlob {
    /// Track F disjoint material ID (`>= 900_001`).
    pub material_id: u32,
    pub grid_res: u32,
    pub bits_per_cell: u8,
    /// Packed 2-bit (or 1-bit) cell states in LSB-first byte order.
    pub bitmask_bytes: Vec<u8>,
}

impl SoftwareOmmBitmaskBlob {
    /// Quantizes an RGBA8 alpha card into a `grid_res × grid_res` 2-bit `SoftwareOmm` bitmask.
    pub fn from_rgba8_alpha_mask(
        material_id: u32,
        rgba8: &[u8],
        tex_width: u32,
        tex_height: u32,
        grid_res: u32,
        alpha_cutoff: f32,
    ) -> Result<Self, ArborPackError> {
        if material_id < FERNBANK_ARBOR_MATERIAL_ID_MIN {
            return Err(ArborPackError::InvalidFernbankMaterialId(material_id));
        }
        let g = grid_res.clamp(2, 64);
        let total_cells = (g * g) as usize;
        let byte_len = total_cells.div_ceil(4); // 4 cells per byte (2 bits/cell)
        let mut bitmask_bytes = vec![0u8; byte_len];

        let cut_lo = ((alpha_cutoff - 0.15).clamp(0.01, 0.98) * 255.0) as u8;
        let cut_hi = ((alpha_cutoff + 0.15).clamp(0.02, 0.99) * 255.0) as u8;

        for cy in 0..g {
            for cx in 0..g {
                let mut any_opaque = false;
                let mut any_trans = false;
                let mut any_mid = false;

                if tex_width > 0
                    && tex_height > 0
                    && rgba8.len() >= (tex_width * tex_height * 4) as usize
                {
                    let x0 = (cx * tex_width) / g;
                    let x1 = (((cx + 1) * tex_width) / g).max(x0 + 1).min(tex_width);
                    let y0 = (cy * tex_height) / g;
                    let y1 = (((cy + 1) * tex_height) / g).max(y0 + 1).min(tex_height);

                    for py in y0..y1 {
                        for px in x0..x1 {
                            let a = rgba8[((py * tex_width + px) * 4 + 3) as usize];
                            if a >= cut_hi {
                                any_opaque = true;
                            } else if a <= cut_lo {
                                any_trans = true;
                            } else {
                                any_mid = true;
                            }
                        }
                    }
                }

                let state = if any_mid || (any_opaque && any_trans) {
                    SoftwareOmmState::UnknownAlphaTested
                } else if any_opaque {
                    SoftwareOmmState::Opaque
                } else {
                    SoftwareOmmState::Transparent
                };

                let cell_idx = (cy * g + cx) as usize;
                let byte_idx = cell_idx / 4;
                let shift = (cell_idx % 4) * 2;
                bitmask_bytes[byte_idx] |= (state as u8) << shift;
            }
        }

        Ok(Self {
            material_id,
            grid_res: g,
            bits_per_cell: 2,
            bitmask_bytes,
        })
    }

    /// Queries the [`SoftwareOmmState`] at cell `(cx, cy)`.
    #[must_use]
    pub fn query_cell(&self, cx: u32, cy: u32) -> SoftwareOmmState {
        if self.grid_res == 0 {
            return SoftwareOmmState::UnknownAlphaTested;
        }
        let x = cx.min(self.grid_res - 1);
        let y = cy.min(self.grid_res - 1);
        let cell_idx = (y * self.grid_res + x) as usize;
        if self.bits_per_cell == 1 {
            let byte_idx = cell_idx / 8;
            let bit =
                (self.bitmask_bytes.get(byte_idx).copied().unwrap_or(0) >> (cell_idx % 8)) & 1;
            if bit == 1 {
                SoftwareOmmState::Opaque
            } else {
                SoftwareOmmState::Transparent
            }
        } else {
            let byte_idx = cell_idx / 4;
            let shift = (cell_idx % 4) * 2;
            let bits = (self.bitmask_bytes.get(byte_idx).copied().unwrap_or(0b10) >> shift) & 0b11;
            SoftwareOmmState::from_bits(bits)
        }
    }
}

/// Complete cooked botanical asset pack (`FPAB01`) ready for runtime streaming.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArborCookedPack {
    pub species_id: String,
    /// Dedicated Track F Fernbank material ID (`>= 900_001`).
    pub material_id: u32,
    pub source_license: String,
    /// Optional `res://` or `uid://` dependency paths for DAG loading.
    #[serde(default)]
    pub dependencies: Vec<String>,
    /// Canonical lowercase hex SHA-256 over the serialized payload body.
    #[serde(default)]
    pub payload_sha256: String,
    pub eigen_foliage_pack: ArborEigenFoliagePack,
    pub light_field_kan: ArborLightFieldKanBlob,
    pub software_omm_blobs: Vec<SoftwareOmmBitmaskBlob>,
}

impl ArborCookedPack {
    /// Validates Track F Fernbank material ID isolation, clean-room license metadata,
    /// `LightFieldKan2KiB` byte budget, and SHA-256 integrity format.
    pub fn verify(&self) -> Result<(), ArborPackError> {
        if self.species_id.trim().is_empty() {
            return Err(ArborPackError::InvalidData(
                "species_id must not be empty".into(),
            ));
        }
        if self.material_id < FERNBANK_ARBOR_MATERIAL_ID_MIN {
            return Err(ArborPackError::InvalidFernbankMaterialId(self.material_id));
        }
        for omm in &self.software_omm_blobs {
            if omm.material_id < FERNBANK_ARBOR_MATERIAL_ID_MIN {
                return Err(ArborPackError::InvalidFernbankMaterialId(omm.material_id));
            }
        }
        if !self.source_license.contains("MPL-2.0") {
            return Err(ArborPackError::InvalidData(format!(
                "source_license '{}' must declare MPL-2.0",
                self.source_license
            )));
        }
        check_clean_str("species_id", &self.species_id)?;
        check_clean_str("source_license", &self.source_license)?;
        for dep in &self.dependencies {
            check_clean_str("dependency", dep)?;
        }
        if self.light_field_kan.weight_bytes() > 2048 {
            return Err(ArborPackError::KanBudgetExceeded(
                self.light_field_kan.weight_bytes(),
            ));
        }
        if !self.payload_sha256.is_empty()
            && (self.payload_sha256.len() != 64
                || !self.payload_sha256.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(ArborPackError::InvalidData(
                "payload_sha256 must be a 64-char hex SHA-256 digest".into(),
            ));
        }
        Ok(())
    }

    /// Computes approximate resident memory footprint for [`crate::resource_loader::ResidencyBudget`].
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let omm_bytes: usize = self
            .software_omm_blobs
            .iter()
            .map(|b| 16 + b.bitmask_bytes.len())
            .sum();
        128 + self.species_id.len()
            + self.eigen_foliage_pack.resident_bytes()
            + self.light_field_kan.weight_bytes()
            + omm_bytes
    }

    /// Serializes this bundle into a CRC-32 and SHA-256 protected `FPAB01` binary stream.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArborPackError> {
        self.verify()?;
        let payload = self.encode_payload();
        let crc = crc32_ieee(&payload);
        let sha_raw = sha256_bytes(&payload);

        let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
        out.extend_from_slice(ARBOR_PACK_MAGIC);
        out.extend_from_slice(&ARBOR_PACK_VERSION.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&sha_raw);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Deserializes and verifies an `FPAB01` binary stream (magic, version, CRC-32, SHA-256,
    /// and Track F material IDs).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArborPackError> {
        if bytes.len() < HEADER_BYTES {
            return Err(ArborPackError::LengthMismatch(format!(
                "stream too short: {} bytes (need at least {HEADER_BYTES})",
                bytes.len()
            )));
        }
        if &bytes[0..6] != ARBOR_PACK_MAGIC {
            return Err(ArborPackError::InvalidMagic);
        }
        let version = u16::from_le_bytes([bytes[6], bytes[7]]);
        if version != ARBOR_PACK_VERSION {
            return Err(ArborPackError::UnsupportedVersion(version));
        }
        let expected_crc = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        if bytes.len() != HEADER_BYTES + payload_len {
            return Err(ArborPackError::LengthMismatch(format!(
                "header declares {payload_len} payload bytes, stream has {}",
                bytes.len() - HEADER_BYTES
            )));
        }
        let expected_sha = &bytes[16..48];
        let payload = &bytes[HEADER_BYTES..];

        let actual_crc = crc32_ieee(payload);
        if actual_crc != expected_crc {
            return Err(ArborPackError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let actual_sha = sha256_bytes(payload);
        if actual_sha != expected_sha {
            return Err(ArborPackError::Sha256Mismatch {
                expected: bytes_to_hex(expected_sha),
                actual: bytes_to_hex(&actual_sha),
            });
        }

        let mut pack = Self::decode_payload(payload)?;
        pack.payload_sha256 = bytes_to_hex(&actual_sha);
        pack.verify()?;
        Ok(pack)
    }

    fn encode_payload(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(1024);
        w.str(&self.species_id);
        w.u32(self.material_id);
        w.str(&self.source_license);
        w.u32(self.dependencies.len() as u32);
        for d in &self.dependencies {
            w.str(d);
        }

        // EigenFoliage
        let ef = &self.eigen_foliage_pack;
        w.u32(ef.k);
        w.u32(ef.feature_dim);
        w.f32_slice(&ef.mean);
        w.u32(ef.basis_vectors.len() as u32);
        for bv in &ef.basis_vectors {
            w.f32_slice(bv);
        }
        w.f32_slice(&ef.weight_scales);
        w.f32_slice(&ef.singular_values);
        w.u32(ef.instances.len() as u32);
        for inst in &ef.instances {
            for &wt in &inst.weight8.weights {
                w.u8(wt as u8);
            }
            for &t in &inst.translation {
                w.f32(t);
            }
            for &q in &inst.rotation_quat {
                w.f32(q);
            }
            w.f32(inst.uniform_scale);
        }

        // LightFieldKan2KiB
        let kan = &self.light_field_kan;
        w.u8(kan.projection_mode);
        w.f32(kan.bounds_radius);
        w.f32(kan.training_rmse);
        w.u32(kan.weights_f16.len() as u32);
        for &h in &kan.weights_f16 {
            w.u16(h);
        }

        // SoftwareOmm blobs
        w.u32(self.software_omm_blobs.len() as u32);
        for omm in &self.software_omm_blobs {
            w.u32(omm.material_id);
            w.u32(omm.grid_res);
            w.u8(omm.bits_per_cell);
            w.u32(omm.bitmask_bytes.len() as u32);
            w.bytes(&omm.bitmask_bytes);
        }

        w.finish()
    }

    fn decode_payload(payload: &[u8]) -> Result<Self, ArborPackError> {
        let mut r = BinReader::new(payload);
        let species_id = r.string()?;
        let material_id = r.u32()?;
        let source_license = r.string()?;
        let dep_len = r.len_capped("dependencies", MAX_PACK_VEC_LEN)?;
        let mut dependencies = Vec::with_capacity(dep_len);
        for _ in 0..dep_len {
            dependencies.push(r.string()?);
        }

        let k = r.u32()?;
        let feature_dim = r.u32()?;
        let mean = r.f32_vec("eigen.mean")?;
        let bv_len = r.len_capped("eigen.basis_vectors", MAX_PACK_VEC_LEN)?;
        let mut basis_vectors = Vec::with_capacity(bv_len);
        for _ in 0..bv_len {
            basis_vectors.push(r.f32_vec("eigen.basis_vector")?);
        }
        let weight_scales = r.f32_vec("eigen.weight_scales")?;
        let singular_values = r.f32_vec("eigen.singular_values")?;
        let inst_len = r.len_capped("eigen.instances", MAX_PACK_VEC_LEN)?;
        let mut instances = Vec::with_capacity(inst_len);
        for _ in 0..inst_len {
            let mut weights = [0i8; 8];
            for slot in &mut weights {
                *slot = r.u8()? as i8;
            }
            let translation = [
                r.f32_finite("inst.t")?,
                r.f32_finite("inst.t")?,
                r.f32_finite("inst.t")?,
            ];
            let rotation_quat = [
                r.f32_finite("inst.q")?,
                r.f32_finite("inst.q")?,
                r.f32_finite("inst.q")?,
                r.f32_finite("inst.q")?,
            ];
            let uniform_scale = r.f32_finite("inst.scale")?;
            instances.push(ArborEigenFoliageInstance {
                weight8: ArborEigenFoliageWeight8 { weights },
                translation,
                rotation_quat,
                uniform_scale,
            });
        }

        let projection_mode = r.u8()?;
        let bounds_radius = r.f32_finite("kan.bounds_radius")?;
        let training_rmse = r.f32_finite("kan.training_rmse")?;
        let kan_len = r.len_capped("kan.weights_f16", 2048)?;
        let mut weights_f16 = Vec::with_capacity(kan_len);
        for _ in 0..kan_len {
            weights_f16.push(r.u16()?);
        }

        let omm_len = r.len_capped("software_omm_blobs", MAX_PACK_VEC_LEN)?;
        let mut software_omm_blobs = Vec::with_capacity(omm_len);
        for _ in 0..omm_len {
            let omm_mat = r.u32()?;
            let grid_res = r.u32()?;
            let bits_per_cell = r.u8()?;
            let raw_len = r.len_capped("omm.bitmask_bytes", MAX_PACK_VEC_LEN)?;
            let bitmask_bytes = r.take(raw_len)?.to_vec();
            software_omm_blobs.push(SoftwareOmmBitmaskBlob {
                material_id: omm_mat,
                grid_res,
                bits_per_cell,
                bitmask_bytes,
            });
        }

        if r.remaining() != 0 {
            return Err(ArborPackError::InvalidData(format!(
                "unexpected trailing {} bytes in FPAB01 payload",
                r.remaining()
            )));
        }

        Ok(Self {
            species_id,
            material_id,
            source_license,
            dependencies,
            payload_sha256: String::new(),
            eigen_foliage_pack: ArborEigenFoliagePack {
                k,
                feature_dim,
                mean,
                basis_vectors,
                weight_scales,
                singular_values,
                instances,
            },
            light_field_kan: ArborLightFieldKanBlob {
                weights_f16,
                projection_mode,
                bounds_radius,
                training_rmse,
            },
            software_omm_blobs,
        })
    }
}

/// [`ResourceFormatLoader`] decoding `FPAB01` `.fpab` binary packs and `.arbor.json` manifests
/// into [`ResourcePayload::Custom`] (`ArborCookedPack`) for [`ResourceLoader`] & [`crate::resource_loader::ResidencyBudget`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ArborPackFormatLoader;

impl ResourceFormatLoader for ArborPackFormatLoader {
    fn name(&self) -> &str {
        "ArborPackFormatLoader"
    }

    fn recognizes(&self, canonical_path: &str, type_hint: Option<&str>) -> bool {
        canonical_path.ends_with(".fpab")
            || canonical_path.ends_with(".arbor.json")
            || type_hint == Some("ArborCookedPack")
    }

    fn parse_stage(
        &self,
        canonical_path: &str,
        bytes: &[u8],
    ) -> Result<ParsedResourceStage, ResourceLoadError> {
        let pack = if bytes.len() >= 6 && &bytes[0..6] == ARBOR_PACK_MAGIC {
            ArborCookedPack::from_bytes(bytes).map_err(|e| ResourceLoadError::DecodeError {
                path: canonical_path.to_owned(),
                message: e.to_string(),
            })?
        } else {
            let mut decoded: ArborCookedPack =
                serde_json::from_slice(bytes).map_err(|e| ResourceLoadError::DecodeError {
                    path: canonical_path.to_owned(),
                    message: e.to_string(),
                })?;
            let expected_sha = sha256_hex(&decoded.encode_payload());
            if !decoded.payload_sha256.is_empty() && decoded.payload_sha256 != expected_sha {
                return Err(ResourceLoadError::DecodeError {
                    path: canonical_path.to_owned(),
                    message: ArborPackError::Sha256Mismatch {
                        expected: decoded.payload_sha256,
                        actual: expected_sha,
                    }
                    .to_string(),
                });
            }
            if decoded.payload_sha256.is_empty() {
                decoded.payload_sha256 = expected_sha;
            }
            decoded
                .verify()
                .map_err(|e| ResourceLoadError::DecodeError {
                    path: canonical_path.to_owned(),
                    message: e.to_string(),
                })?;
            decoded
        };

        let dependencies = pack.dependencies.clone();
        let resident_bytes = pack.resident_bytes().max(bytes.len());
        Ok(ParsedResourceStage {
            dependencies,
            payload: Some(ResourcePayload::custom(pack)),
            resident_bytes,
            type_hint: "ArborCookedPack".to_owned(),
        })
    }
}

/// Registers [`ArborPackFormatLoader`] with `loader` (precedence ahead of built-in JSON/raw loaders).
pub fn register_arbor_format_loader(loader: &ResourceLoader) {
    loader.register_format_loader(Arc::new(ArborPackFormatLoader));
}

fn check_clean_str(field: &str, value: &str) -> Result<(), ArborPackError> {
    let lower = value.to_ascii_lowercase();
    for tok in FORBIDDEN_TOKENS {
        if lower.contains(tok) {
            return Err(ArborPackError::InvalidData(format!(
                "{field} '{value}' contains forbidden token '{tok}'"
            )));
        }
    }
    Ok(())
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn bytes(&mut self, slice: &[u8]) {
        self.buf.extend_from_slice(slice);
    }
    fn str(&mut self, s: &str) {
        let raw = s.as_bytes();
        self.u32(raw.len() as u32);
        self.buf.extend_from_slice(raw);
    }
    fn f32_slice(&mut self, slice: &[f32]) {
        self.u32(slice.len() as u32);
        for &v in slice {
            self.f32(v);
        }
    }
    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

struct BinReader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> BinReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }
    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.cursor)
    }
    fn take(&mut self, len: usize) -> Result<&'a [u8], ArborPackError> {
        if self.remaining() < len {
            return Err(ArborPackError::LengthMismatch(format!(
                "unexpected EOF at {}, needed {len} bytes",
                self.cursor
            )));
        }
        let slice = &self.bytes[self.cursor..self.cursor + len];
        self.cursor += len;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, ArborPackError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, ArborPackError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, ArborPackError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn len_capped(&mut self, ctx: &str, max: usize) -> Result<usize, ArborPackError> {
        let n = self.u32()? as usize;
        if n > max {
            return Err(ArborPackError::InvalidData(format!(
                "{ctx} length {n} exceeds safety cap {max}"
            )));
        }
        Ok(n)
    }
    fn f32_finite(&mut self, ctx: &str) -> Result<f32, ArborPackError> {
        let b = self.take(4)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() {
            return Err(ArborPackError::InvalidData(format!(
                "non-finite f32 in {ctx}"
            )));
        }
        Ok(v)
    }
    fn f32_vec(&mut self, ctx: &str) -> Result<Vec<f32>, ArborPackError> {
        let len = self.len_capped(ctx, MAX_PACK_VEC_LEN)?;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.f32_finite(ctx)?);
        }
        Ok(out)
    }
    fn string(&mut self) -> Result<String, ArborPackError> {
        let len = self.len_capped("string", MAX_PACK_STR_LEN)?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| ArborPackError::InvalidData("invalid UTF-8 string".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource_loader::{
        LoadPriority, MemoryResourceSource, ResidencyBudget, ResourceLoaderConfig, ResourceSource,
    };

    fn sample_pack(material_id: u32) -> ArborCookedPack {
        let mut rgba = vec![0u8; 8 * 8 * 4];
        for y in 0..8 {
            for x in 0..8 {
                let idx = (y * 8 + x) * 4;
                rgba[idx + 1] = 180;
                rgba[idx + 3] = if x < 4 && y < 4 { 255 } else { 0 };
            }
        }
        let omm = SoftwareOmmBitmaskBlob::from_rgba8_alpha_mask(material_id, &rgba, 8, 8, 4, 0.5)
            .expect("build OMM blob");

        ArborCookedPack {
            species_id: "fernbank_coastal_oak".into(),
            material_id,
            source_license: ARBOR_CLEAN_ROOM_LICENSE.into(),
            dependencies: Vec::new(),
            payload_sha256: String::new(),
            eigen_foliage_pack: ArborEigenFoliagePack {
                k: 8,
                feature_dim: 24,
                mean: vec![0.1; 24],
                basis_vectors: vec![vec![0.2; 24]; 8],
                weight_scales: vec![0.05; 8],
                singular_values: vec![1.0; 8],
                instances: vec![ArborEigenFoliageInstance {
                    weight8: ArborEigenFoliageWeight8 {
                        weights: [10, -5, 3, 0, 1, -2, 4, 8],
                    },
                    translation: [1.0, 4.0, -2.0],
                    rotation_quat: [0.0, 0.0, 0.0, 1.0],
                    uniform_scale: 1.05,
                }],
            },
            light_field_kan: ArborLightFieldKanBlob {
                weights_f16: vec![0x3c00; 801], // 1602 B <= 2048 B
                projection_mode: 1,
                bounds_radius: 4.5,
                training_rmse: 0.02,
            },
            software_omm_blobs: vec![omm],
        }
    }

    #[test]
    fn fpab01_binary_roundtrip_and_sha256_tamper_detection() {
        let pack = sample_pack(900_101);
        let bytes = pack.to_bytes().expect("serialize FPAB01");
        assert_eq!(&bytes[0..6], b"FPAB01");

        let decoded = ArborCookedPack::from_bytes(&bytes).expect("decode FPAB01");
        assert_eq!(decoded.species_id, pack.species_id);
        assert_eq!(decoded.material_id, 900_101);
        assert_eq!(decoded.payload_sha256.len(), 64);
        assert_eq!(decoded.eigen_foliage_pack, pack.eigen_foliage_pack);
        assert_eq!(decoded.light_field_kan, pack.light_field_kan);
        assert_eq!(decoded.software_omm_blobs, pack.software_omm_blobs);

        // Tampering payload flips CRC/SHA check.
        let mut tampered = bytes.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x55;
        assert!(matches!(
            ArborCookedPack::from_bytes(&tampered),
            Err(ArborPackError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn rejects_non_fernbank_material_ids_below_900001() {
        let mut bad = sample_pack(900_101);
        bad.material_id = 42;
        assert!(matches!(
            bad.to_bytes(),
            Err(ArborPackError::InvalidFernbankMaterialId(42))
        ));
        assert!(matches!(
            SoftwareOmmBitmaskBlob::from_rgba8_alpha_mask(500, &[255; 16], 2, 2, 2, 0.5),
            Err(ArborPackError::InvalidFernbankMaterialId(500))
        ));
    }

    #[test]
    fn software_omm_bitmask_distinguishes_opaque_and_transparent_quadrants() {
        let pack = sample_pack(900_102);
        let omm = &pack.software_omm_blobs[0];
        assert_eq!(omm.query_cell(0, 0), SoftwareOmmState::Opaque);
        assert_eq!(omm.query_cell(3, 3), SoftwareOmmState::Transparent);
    }

    #[test]
    fn resource_loader_loads_fpab01_into_custom_payload_and_respects_residency_budget() {
        let mem = Arc::new(MemoryResourceSource::new());
        let p1 = sample_pack(900_201);
        let p2 = sample_pack(900_202);
        let b1 = p1.to_bytes().expect("fpab 1");
        let b2 = p2.to_bytes().expect("fpab 2");

        mem.insert("res://foliage/oak.fpab", b1)
            .expect("insert oak");
        mem.insert("res://foliage/pine.fpab", b2)
            .expect("insert pine");

        let tight_budget = p1.resident_bytes() + 64;
        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 1,
                budget: ResidencyBudget::new(tight_budget),
                default_priority: LoadPriority::Normal,
            },
        );
        register_arbor_format_loader(&loader);

        let guard1 = loader
            .load_blocking("res://foliage/oak.fpab", LoadPriority::Normal)
            .expect("load oak.fpab");
        let loaded1 = guard1
            .payload
            .downcast_ref::<ArborCookedPack>()
            .expect("downcast ArborCookedPack");
        assert_eq!(loaded1.material_id, 900_201);
        assert_eq!(loaded1.payload_sha256.len(), 64);

        // Drop guard1 so oak.fpab is unpinned and evictable when pine.fpab loads under tight budget.
        drop(guard1);

        let guard2 = loader
            .load_blocking("res://foliage/pine.fpab", LoadPriority::Normal)
            .expect("load pine.fpab");
        let loaded2 = guard2
            .payload
            .downcast_ref::<ArborCookedPack>()
            .expect("downcast pine");
        assert_eq!(loaded2.material_id, 900_202);
        assert!(loader.resident_bytes() <= tight_budget);
    }
}
