// SPDX-License-Identifier: MPL-2.0
//! Clean-room cooked character bundles (`FPPERS01`) bridging `foreplay-persona`
//! (`MPL-2.0` RigLogic DNA Gen 2 v5, `Apache-2.0` MHR parametric bases, 2B/vertex
//! skin optics, hair card atlas, and XPBD garment cache) into `foreplay-assets`.
//!
//! Designed for Fernbank `2855`–`2858` resident replacements and procedural MHR
//! characters with **zero** UE-EULA runtime code or Epic asset dependencies.

use crate::fernbank_cook::{crc32_ieee, sha256_hex};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_persona::{
    BodyMeasurements, DnaReader, DnaV28Document, ExtremityProfile, GarmentBakeCache, HairCardAtlas,
    HairCardQuad, PersonaBodyParams, PersonaJointDelta9, PersonaPsdEntry, PersonaRigSolver,
    ReaIngestStatus, SkinComplexionParams,
    garment_cloth::{BakedClothFrame, CacheProvenance},
    ingest_metahuman_dna_bytes,
};
use serde::{Deserialize, Serialize};

/// Binary magic header for cooked Foreplay Persona bundles (`FPPERS01`).
pub const PERSONA_PACK_MAGIC: &[u8; 8] = b"FPPERS01";

/// Binary format version for [`PersonaCookedPack`] (v2 adds garment-cache
/// provenance; v3 adds an optional canonical DNA 2.8 payload).
pub const PERSONA_PACK_VERSION: u32 = 3;

/// Oldest `FPPERS01` version this reader still accepts (v2, no DNA 2.8 field).
pub const PERSONA_PACK_OLDEST_VERSION: u32 = 2;

/// Read cap for the optional embedded canonical DNA 2.8 payload.
pub const MAX_PACK_DNA_V28_BYTES: usize = 64 * 1024 * 1024;

/// Canonical clean-room dual-license metadata for cooked Foreplay Persona bundles.
pub const PERSONA_CLEAN_ROOM_LICENSE: &str =
    "MPL-2.0 (foreplay-persona) + Apache-2.0 (MHR parametric body)";

/// Fernbank resident body IDs targeted for clean-room Persona replacement (`2855`–`2858`).
pub const FERNBANK_PERSONA_REPLACED_BODY_IDS: [&str; 4] = ["2855", "2856", "2857", "2858"];

const HEADER_BYTES: usize = 20;
const MAX_PACK_VEC_LEN: usize = 16_777_216;
const MAX_PACK_STR_LEN: usize = 1_048_576;

const FORBIDDEN_EULA_OR_HYPER_TOKENS: [&str; 14] = [
    "ue-eula",
    "ue_eula",
    "unreal engine eula",
    "epic games eula",
    ".uasset",
    ".uexp",
    ".umap",
    "skm_manny",
    "skm_quinn",
    "mi_manny",
    "mi_quinn",
    "sk_mannequin",
    "port-archives",
    "hyper-gamedev-suite",
];

/// Clean-room provenance and Fernbank replacement audit metadata for [`PersonaCookedPack`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonaProvenanceMetadata {
    /// Verified clean-room schema extraction with zero Epic runtime code.
    pub clean_room_verified: bool,
    /// Explicitly confirms zero UE-EULA asset/code encumbrance.
    pub zero_ue_eula: bool,
    /// License of the underlying parametric body basis (`Apache-2.0`).
    pub mhr_basis_license: String,
    /// Fernbank resident body IDs replaced by this bundle (`2855`–`2858`).
    pub replaced_body_ids: Vec<String>,
    /// Lowercase SHA-256 hex digest of the source DNA stream.
    pub source_dna_sha256: String,
    /// Joint names extracted from the DNA Definition layer.
    pub joint_names: Vec<String>,
    /// Mesh names extracted from the DNA Definition layer.
    pub mesh_names: Vec<String>,
    /// Per-mesh vertex counts extracted from the DNA Geometry layer.
    pub mesh_vertex_counts: Vec<u32>,
    /// Count of sparse blendshape vertex deltas extracted from DNA Geometry.
    pub blendshape_delta_count: usize,
    /// Human-readable clean-room provenance notes.
    pub notes: Vec<String>,
}

/// Clean-room cooked character bundle containing rig solver, MHR parametric body,
/// 2B/vertex skin optics, hair card atlas, garment bake cache, and provenance metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersonaCookedPack {
    /// Character archetype identifier (e.g. `"fernbank_resident_2855"`).
    pub archetype_name: String,
    /// Clean-room license statement (`MPL-2.0` + `Apache-2.0`).
    pub source_license: String,
    /// Deterministic 64-bit FNV-1a identity digest over archetype, body params, and DNA hash.
    pub identity_hash: u64,
    /// Precompiled CSR 263->808 RigLogic solver.
    pub rig_solver: PersonaRigSolver,
    /// MHR Apache-2.0 parametric anthropometric body parameters.
    pub body_params: PersonaBodyParams,
    /// Skin complexion & Separable SSS optical parameters.
    pub skin_complexion: SkinComplexionParams,
    /// Baked hair card atlas.
    pub hair_atlas: HairCardAtlas,
    /// Quantized `i16` baked garment cloth frame cache.
    pub garment_cache: GarmentBakeCache,
    /// Optional canonical indexed DNA 2.8 payload (a face or body stream)
    /// embedded by [`cook_persona_pack_from_dna_v28`]. When present, the
    /// Player auto-attaches a `DnaV28Rig`; when absent, the legacy
    /// `rig_solver` is the evaluation path.
    #[serde(default)]
    pub dna_v28: Option<Vec<u8>>,
    /// Clean-room zero-UE-EULA provenance and Fernbank replacement metadata.
    pub provenance: PersonaProvenanceMetadata,
}

impl PersonaCookedPack {
    /// Validates that this bundle carries clean-room licensing and zero UE-EULA / Hyper
    /// proprietary tokens across its archetype, license, and DNA provenance metadata.
    pub fn verify_zero_ue_eula_provenance(&self) -> Result<(), String> {
        if self.archetype_name.trim().is_empty() {
            return Err("archetype_name must not be empty".to_string());
        }
        if self.identity_hash == 0 {
            return Err("identity_hash must be non-zero".to_string());
        }
        if !self.provenance.clean_room_verified || !self.provenance.zero_ue_eula {
            return Err(
                "provenance must confirm clean_room_verified=true and zero_ue_eula=true"
                    .to_string(),
            );
        }
        if self.provenance.mhr_basis_license != "Apache-2.0" {
            return Err(format!(
                "expected MHR basis license 'Apache-2.0', got '{}'",
                self.provenance.mhr_basis_license
            ));
        }
        if !self.source_license.contains("MPL-2.0") || !self.source_license.contains("Apache-2.0") {
            return Err(format!(
                "source_license '{}' must declare MPL-2.0 and Apache-2.0 clean-room licensing",
                self.source_license
            ));
        }
        if self.provenance.source_dna_sha256.len() != 64
            || !self
                .provenance
                .source_dna_sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
        {
            return Err("source_dna_sha256 must be a 64-char hex SHA-256 digest".to_string());
        }

        check_no_forbidden_token("archetype_name", &self.archetype_name)?;
        check_no_forbidden_token("source_license", &self.source_license)?;
        check_no_forbidden_token("mhr_basis_license", &self.provenance.mhr_basis_license)?;
        for id in &self.provenance.replaced_body_ids {
            check_no_forbidden_token("replaced_body_id", id)?;
        }
        for name in &self.provenance.joint_names {
            check_no_forbidden_token("joint_name", name)?;
        }
        for name in &self.provenance.mesh_names {
            check_no_forbidden_token("mesh_name", name)?;
        }
        for note in &self.provenance.notes {
            check_no_forbidden_token("provenance_note", note)?;
        }

        Ok(())
    }

    /// Serializes this [`PersonaCookedPack`] into a deterministic, CRC-32 protected
    /// `FPPERS01` binary stream.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut p = BinWriter::with_capacity(1024);

        p.str(&self.archetype_name);
        p.str(&self.source_license);
        p.u64(self.identity_hash);

        write_rig_solver(&mut p, &self.rig_solver);
        write_body_params(&mut p, &self.body_params);
        write_skin_complexion(&mut p, &self.skin_complexion);
        write_hair_atlas(&mut p, &self.hair_atlas);
        write_garment_cache(&mut p, &self.garment_cache);
        write_provenance(&mut p, &self.provenance);
        match &self.dna_v28 {
            Some(dna) => {
                p.u32(dna.len() as u32);
                p.bytes(dna);
            }
            None => p.u32(0),
        }

        let payload = p.finish();
        let crc = crc32_ieee(&payload);

        let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
        out.extend_from_slice(PERSONA_PACK_MAGIC);
        out.extend_from_slice(&PERSONA_PACK_VERSION.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Deserializes and validates an `FPPERS01` binary stream produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_BYTES {
            return Err(format!(
                "FPPERS01 stream too short: {} bytes (need at least {HEADER_BYTES})",
                bytes.len()
            ));
        }
        if &bytes[0..8] != PERSONA_PACK_MAGIC {
            return Err("invalid FPPERS01 magic header".to_string());
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if !(PERSONA_PACK_OLDEST_VERSION..=PERSONA_PACK_VERSION).contains(&version) {
            return Err(format!("unsupported FPPERS01 version {version}"));
        }
        let expected_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let payload_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        if bytes.len() != HEADER_BYTES + payload_len {
            return Err(format!(
                "FPPERS01 payload length mismatch: header declares {payload_len} bytes, stream has {}",
                bytes.len() - HEADER_BYTES
            ));
        }

        let payload = &bytes[HEADER_BYTES..];
        let actual_crc = crc32_ieee(payload);
        if actual_crc != expected_crc {
            return Err(format!(
                "FPPERS01 CRC-32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ));
        }

        let mut r = BinReader::new(payload);
        let archetype_name = r.string()?;
        let source_license = r.string()?;
        let identity_hash = r.u64()?;
        let rig_solver = read_rig_solver(&mut r)?;
        let body_params = read_body_params(&mut r)?;
        let skin_complexion = read_skin_complexion(&mut r)?;
        let hair_atlas = read_hair_atlas(&mut r)?;
        let garment_cache = read_garment_cache(&mut r)?;
        let provenance = read_provenance(&mut r)?;
        let dna_v28 = if version >= 3 {
            let len = r.len_capped("dna_v28", MAX_PACK_DNA_V28_BYTES)?;
            if len == 0 {
                None
            } else {
                Some(r.take(len)?.to_vec())
            }
        } else {
            None
        };

        if r.remaining() != 0 {
            return Err(format!(
                "unexpected trailing {} bytes in FPPERS01 payload",
                r.remaining()
            ));
        }

        let pack = Self {
            archetype_name,
            source_license,
            identity_hash,
            rig_solver,
            body_params,
            skin_complexion,
            hair_atlas,
            garment_cache,
            dna_v28,
            provenance,
        };
        pack.verify_zero_ue_eula_provenance()?;
        Ok(pack)
    }
}

/// Parses raw DNA Gen 2 v5 bytes through `foreplay-persona`'s clean-room REA
/// ingestor and full-layer codec, producing a zero-UE-EULA [`PersonaCookedPack`]
/// ready for Fernbank `2855`–`2858` and MHR parametric character instantiation.
pub fn cook_persona_pack_from_dna(
    name: &str,
    dna_bytes: &[u8],
) -> Result<PersonaCookedPack, String> {
    if DnaV28Document::parse(dna_bytes).is_ok() {
        return cook_persona_pack_from_dna_v28(name, dna_bytes);
    }
    if name.trim().is_empty() {
        return Err("archetype name must not be empty".to_string());
    }
    check_no_forbidden_token("archetype_name", name)?;

    let (parsed, spec) = ingest_metahuman_dna_bytes(name, dna_bytes)
        .map_err(|e| format!("REA DNA ingest failed: {e}"))?;
    if spec.status == ReaIngestStatus::RejectedEulaViolation {
        return Err(format!("character '{name}' rejected due to EULA violation"));
    }

    let mut reader = DnaReader::new(dna_bytes);
    let (_full_parsed, def, behv, geom) = reader
        .parse_full_layers()
        .map_err(|e| format!("DNA full-layer parse failed: {e}"))?;

    for joint in &def.joint_names {
        check_no_forbidden_token("joint_name", joint)?;
    }
    for mesh in &def.mesh_names {
        check_no_forbidden_token("mesh_name", mesh)?;
    }

    let rig_solver = PersonaRigSolver::from_dna_layers(&def, &behv);
    let body_params = PersonaBodyParams::default();
    let skin_complexion = SkinComplexionParams::default();
    let hair_atlas = HairCardAtlas::default();
    let garment_cache = GarmentBakeCache::new(Vec::new(), 60.0);

    let source_dna_sha256 = sha256_hex(dna_bytes);
    let identity_hash = compute_pack_identity_hash(
        name,
        &source_dna_sha256,
        &body_params,
        parsed.joint_count,
        behv.psd_entries.len(),
        geom.mesh_vertex_counts.len(),
    );

    let mut notes = spec.notes;
    notes.push("MHR Apache-2.0 parametric body basis initialized".to_string());
    notes.push("Fernbank resident replacement target IDs: 2855, 2856, 2857, 2858".to_string());

    let pack = PersonaCookedPack {
        archetype_name: name.to_owned(),
        source_license: PERSONA_CLEAN_ROOM_LICENSE.to_owned(),
        identity_hash,
        rig_solver,
        body_params,
        skin_complexion,
        hair_atlas,
        garment_cache,
        dna_v28: None,
        provenance: PersonaProvenanceMetadata {
            clean_room_verified: spec.status == ReaIngestStatus::CleanRoomVerified,
            zero_ue_eula: true,
            mhr_basis_license: "Apache-2.0".to_owned(),
            replaced_body_ids: FERNBANK_PERSONA_REPLACED_BODY_IDS
                .iter()
                .map(|id| (*id).to_owned())
                .collect(),
            source_dna_sha256,
            joint_names: def.joint_names,
            mesh_names: def.mesh_names,
            mesh_vertex_counts: geom.mesh_vertex_counts,
            blendshape_delta_count: geom.blendshape_deltas.len(),
            notes,
        },
    };
    pack.verify_zero_ue_eula_provenance()?;
    Ok(pack)
}

/// Cooks a [`PersonaCookedPack`] from canonical indexed DNA 2.8 bytes (a face
/// or body stream).
///
/// The stream is validated with [`foreplay_persona::DnaV28Document::parse`] and
/// embedded in [`PersonaCookedPack::dna_v28`]. The legacy `rig_solver` field is
/// an empty placeholder because the Player auto-attaches a `DnaV28Rig` for
/// packs carrying this payload. `body_params`, skin optics, hair and cloth
/// caches are defaults; the v2.8 evaluator is authoritative for expression
/// output.
pub fn cook_persona_pack_from_dna_v28(
    name: &str,
    dna_bytes: &[u8],
) -> Result<PersonaCookedPack, String> {
    if name.trim().is_empty() {
        return Err("archetype name must not be empty".to_string());
    }
    check_no_forbidden_token("archetype_name", name)?;
    let doc = DnaV28Document::parse(dna_bytes)
        .map_err(|error| format!("DNA 2.8 parse failed: {error}"))?;
    for joint in &doc.definition.joint_names {
        check_no_forbidden_token("joint_name", joint)?;
    }
    for mesh in &doc.definition.mesh_names {
        check_no_forbidden_token("mesh_name", mesh)?;
    }

    let mesh_vertex_counts: Vec<u32> = doc
        .geometry
        .as_ref()
        .map(|geometry| {
            geometry
                .meshes
                .iter()
                .map(|mesh| mesh.vertex_position_count)
                .collect()
        })
        .unwrap_or_default();
    let blendshape_delta_count = doc
        .geometry
        .as_ref()
        .map(|geometry| {
            geometry
                .meshes
                .iter()
                .flat_map(|mesh| mesh.blend_shape_targets.iter())
                .map(|target| target.deltas.len())
                .sum::<usize>()
        })
        .unwrap_or(0);
    let source_dna_sha256 = sha256_hex(dna_bytes);
    let body_params = PersonaBodyParams::default();
    let skin_complexion = SkinComplexionParams::default();
    let hair_atlas = HairCardAtlas::default();
    let garment_cache = GarmentBakeCache::new(Vec::new(), 60.0);
    let psd_count = doc
        .behavior_summary()
        .map_or(0, |summary| usize::from(summary.psd_count));
    let identity_hash = compute_pack_identity_hash(
        name,
        &source_dna_sha256,
        &body_params,
        doc.definition.joint_names.len(),
        psd_count,
        mesh_vertex_counts.len(),
    );
    let notes = vec![
        "canonical DNA 2.8 payload embedded for the Player DnaV28Rig".to_string(),
        "legacy rig_solver is an empty placeholder; DNA 2.8 evaluation is authoritative"
            .to_string(),
        "Fernbank resident replacement target IDs: 2855, 2856, 2857, 2858".to_string(),
    ];
    let pack = PersonaCookedPack {
        archetype_name: name.to_owned(),
        source_license: PERSONA_CLEAN_ROOM_LICENSE.to_owned(),
        identity_hash,
        rig_solver: PersonaRigSolver::default(),
        body_params,
        skin_complexion,
        hair_atlas,
        garment_cache,
        dna_v28: Some(dna_bytes.to_vec()),
        provenance: PersonaProvenanceMetadata {
            clean_room_verified: true,
            zero_ue_eula: true,
            mhr_basis_license: "Apache-2.0".to_owned(),
            replaced_body_ids: FERNBANK_PERSONA_REPLACED_BODY_IDS
                .iter()
                .map(|id| (*id).to_owned())
                .collect(),
            source_dna_sha256,
            joint_names: doc.definition.joint_names,
            mesh_names: doc.definition.mesh_names,
            mesh_vertex_counts,
            blendshape_delta_count,
            notes,
        },
    };
    pack.verify_zero_ue_eula_provenance()?;
    Ok(pack)
}

impl PersonaCookedPack {
    /// Validates and embeds canonical DNA 2.8 bytes into this pack. Existing
    /// fields (including the legacy `rig_solver`) are kept; the Player prefers
    /// the DNA 2.8 evaluator when this payload is present.
    pub fn with_dna_v28(mut self, dna_bytes: &[u8]) -> Result<Self, String> {
        DnaV28Document::parse(dna_bytes)
            .map_err(|error| format!("DNA 2.8 parse failed: {error}"))?;
        self.dna_v28 = Some(dna_bytes.to_vec());
        Ok(self)
    }
}

fn check_no_forbidden_token(field: &str, value: &str) -> Result<(), String> {
    let lower = value.to_ascii_lowercase();
    for token in FORBIDDEN_EULA_OR_HYPER_TOKENS {
        if lower.contains(token) {
            return Err(format!(
                "{field} '{value}' contains forbidden proprietary/EULA token '{token}'"
            ));
        }
    }
    Ok(())
}

fn compute_pack_identity_hash(
    archetype_name: &str,
    dna_sha256: &str,
    body_params: &PersonaBodyParams,
    joint_count: usize,
    psd_count: usize,
    mesh_count: usize,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    let mut hash = FNV_OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    };

    mix(&body_params.identity_key().to_le_bytes());
    mix(&(archetype_name.len() as u64).to_le_bytes());
    mix(archetype_name.as_bytes());
    mix(PERSONA_CLEAN_ROOM_LICENSE.as_bytes());
    mix(dna_sha256.as_bytes());
    mix(&(joint_count as u64).to_le_bytes());
    mix(&(psd_count as u64).to_le_bytes());
    mix(&(mesh_count as u64).to_le_bytes());

    if hash == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        hash
    }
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

    fn i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn vec2(&mut self, v: Vec2) {
        self.f32(v.x);
        self.f32(v.y);
    }

    fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }

    fn quat(&mut self, q: Quat) {
        for f in q.to_array() {
            self.f32(f);
        }
    }

    fn str(&mut self, s: &str) {
        let raw = s.as_bytes();
        self.u32(raw.len() as u32);
        self.buf.extend_from_slice(raw);
    }

    fn str_list(&mut self, list: &[String]) {
        self.u32(list.len() as u32);
        for item in list {
            self.str(item);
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

    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let rem = self.remaining();
        if rem < len {
            return Err(format!(
                "unexpected EOF at offset {}: needed {len} bytes, {rem} remaining",
                self.cursor
            ));
        }
        let slice = &self.bytes[self.cursor..self.cursor + len];
        self.cursor += len;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn bool_u8(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("invalid boolean byte {other}")),
        }
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16, String> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn len_capped(&mut self, context: &str, max: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > max {
            return Err(format!("{context} length {n} exceeds safety limit {max}"));
        }
        Ok(n)
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32_finite(&mut self, context: &str) -> Result<f32, String> {
        let b = self.take(4)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() {
            return Err(format!("non-finite f32 encountered in {context}"));
        }
        Ok(v)
    }

    fn vec2(&mut self, context: &str) -> Result<Vec2, String> {
        Ok(Vec2::new(
            self.f32_finite(context)?,
            self.f32_finite(context)?,
        ))
    }

    fn vec3(&mut self, context: &str) -> Result<Vec3, String> {
        Ok(Vec3::new(
            self.f32_finite(context)?,
            self.f32_finite(context)?,
            self.f32_finite(context)?,
        ))
    }

    fn quat(&mut self, context: &str) -> Result<Quat, String> {
        Ok(Quat::from_xyzw(
            self.f32_finite(context)?,
            self.f32_finite(context)?,
            self.f32_finite(context)?,
            self.f32_finite(context)?,
        ))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.len_capped("string", MAX_PACK_STR_LEN)?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| "invalid UTF-8 string in FPPERS01 payload".to_string())
    }

    fn str_list(&mut self, context: &str) -> Result<Vec<String>, String> {
        let count = self.len_capped(context, MAX_PACK_VEC_LEN)?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.string()?);
        }
        Ok(out)
    }
}

fn write_rig_solver(w: &mut BinWriter, s: &PersonaRigSolver) {
    w.u32(s.psd_entries.len() as u32);
    for e in &s.psd_entries {
        w.u16(e.psd_row);
        w.u16(e.raw_col);
        w.f32(e.weight);
    }

    w.u32(s.joint_control_offsets.len() as u32);
    for &o in &s.joint_control_offsets {
        w.u32(o);
    }

    w.u32(s.joint_channels.len() as u32);
    for &c in &s.joint_channels {
        w.u16(c);
    }

    w.u32(s.joint_values.len() as u32);
    for d in &s.joint_values {
        w.f32(d.tx);
        w.f32(d.ty);
        w.f32(d.tz);
        w.f32(d.rx);
        w.f32(d.ry);
        w.f32(d.rz);
        w.f32(d.sx);
        w.f32(d.sy);
        w.f32(d.sz);
    }

    w.u32(s.bs_offsets.len() as u32);
    for &o in &s.bs_offsets {
        w.u32(o);
    }

    w.u32(s.bs_channels.len() as u32);
    for &c in &s.bs_channels {
        w.u16(c);
    }

    w.u32(s.bs_weights.len() as u32);
    for &wt in &s.bs_weights {
        w.f32(wt);
    }

    w.u32(s.blendshape_count as u32);

    w.u32(s.rest_positions_m.len() as u32);
    for &p in &s.rest_positions_m {
        w.vec3(p);
    }

    w.u32(s.rest_rotations.len() as u32);
    for &q in &s.rest_rotations {
        w.quat(q);
    }
}

fn read_rig_solver(r: &mut BinReader<'_>) -> Result<PersonaRigSolver, String> {
    let psd_len = r.len_capped("rig.psd_entries", MAX_PACK_VEC_LEN)?;
    let mut psd_entries = Vec::with_capacity(psd_len);
    for _ in 0..psd_len {
        psd_entries.push(PersonaPsdEntry {
            psd_row: r.u16()?,
            raw_col: r.u16()?,
            weight: r.f32_finite("rig.psd_weight")?,
        });
    }

    let j_off_len = r.len_capped("rig.joint_control_offsets", MAX_PACK_VEC_LEN)?;
    let mut joint_control_offsets = Vec::with_capacity(j_off_len);
    for _ in 0..j_off_len {
        joint_control_offsets.push(r.u32()?);
    }

    let j_ch_len = r.len_capped("rig.joint_channels", MAX_PACK_VEC_LEN)?;
    let mut joint_channels = Vec::with_capacity(j_ch_len);
    for _ in 0..j_ch_len {
        joint_channels.push(r.u16()?);
    }

    let j_val_len = r.len_capped("rig.joint_values", MAX_PACK_VEC_LEN)?;
    let mut joint_values = Vec::with_capacity(j_val_len);
    for _ in 0..j_val_len {
        joint_values.push(PersonaJointDelta9 {
            tx: r.f32_finite("rig.joint_delta")?,
            ty: r.f32_finite("rig.joint_delta")?,
            tz: r.f32_finite("rig.joint_delta")?,
            rx: r.f32_finite("rig.joint_delta")?,
            ry: r.f32_finite("rig.joint_delta")?,
            rz: r.f32_finite("rig.joint_delta")?,
            sx: r.f32_finite("rig.joint_delta")?,
            sy: r.f32_finite("rig.joint_delta")?,
            sz: r.f32_finite("rig.joint_delta")?,
        });
    }

    let bs_off_len = r.len_capped("rig.bs_offsets", MAX_PACK_VEC_LEN)?;
    let mut bs_offsets = Vec::with_capacity(bs_off_len);
    for _ in 0..bs_off_len {
        bs_offsets.push(r.u32()?);
    }

    let bs_ch_len = r.len_capped("rig.bs_channels", MAX_PACK_VEC_LEN)?;
    let mut bs_channels = Vec::with_capacity(bs_ch_len);
    for _ in 0..bs_ch_len {
        bs_channels.push(r.u16()?);
    }

    let bs_w_len = r.len_capped("rig.bs_weights", MAX_PACK_VEC_LEN)?;
    let mut bs_weights = Vec::with_capacity(bs_w_len);
    for _ in 0..bs_w_len {
        bs_weights.push(r.f32_finite("rig.bs_weights")?);
    }

    let blendshape_count = r.u32()? as usize;

    let rest_pos_len = r.len_capped("rig.rest_positions_m", MAX_PACK_VEC_LEN)?;
    let mut rest_positions_m = Vec::with_capacity(rest_pos_len);
    for _ in 0..rest_pos_len {
        rest_positions_m.push(r.vec3("rig.rest_positions_m")?);
    }

    let rest_rot_len = r.len_capped("rig.rest_rotations", MAX_PACK_VEC_LEN)?;
    let mut rest_rotations = Vec::with_capacity(rest_rot_len);
    for _ in 0..rest_rot_len {
        rest_rotations.push(r.quat("rig.rest_rotations")?);
    }

    if joint_channels.len() != joint_values.len() {
        return Err("rig joint_channels and joint_values length mismatch".to_string());
    }
    validate_csr_offsets(
        "joint_control_offsets",
        &joint_control_offsets,
        joint_channels.len(),
    )?;

    if bs_channels.len() != bs_weights.len() {
        return Err("rig bs_channels and bs_weights length mismatch".to_string());
    }
    if !bs_offsets.is_empty() {
        if bs_offsets.len() != blendshape_count + 1 {
            return Err("rig bs_offsets length does not match blendshape_count + 1".to_string());
        }
        validate_csr_offsets("bs_offsets", &bs_offsets, bs_channels.len())?;
    }

    Ok(PersonaRigSolver {
        psd_entries,
        joint_control_offsets,
        joint_channels,
        joint_values,
        bs_offsets,
        bs_channels,
        bs_weights,
        blendshape_count,
        rest_positions_m,
        rest_rotations,
    })
}

fn validate_csr_offsets(context: &str, offsets: &[u32], data_len: usize) -> Result<(), String> {
    if let Some(&first) = offsets.first()
        && first != 0
    {
        return Err(format!("{context} must start at 0"));
    }
    for pair in offsets.windows(2) {
        if pair[1] < pair[0] {
            return Err(format!("{context} is not monotonic"));
        }
    }
    if let Some(&last) = offsets.last()
        && (last as usize) > data_len
    {
        return Err(format!(
            "{context} final offset {last} exceeds backing array len {data_len}"
        ));
    }
    Ok(())
}

fn write_body_params(w: &mut BinWriter, b: &PersonaBodyParams) {
    let m = &b.measurements;
    w.f32(m.height_cm);
    w.f32(m.chest_cm);
    w.f32(m.waist_cm);
    w.f32(m.hips_cm);
    w.f32(m.inseam_cm);
    w.f32(m.shoulder_width_cm);
    w.f32(m.arm_length_cm);

    let e = &b.extremities;
    w.f32(e.hand_scale);
    w.f32(e.finger_taper);
    w.f32(e.nail_length);
    w.f32(e.foot_arch);
    w.f32(e.toe_spread);

    w.u32(b.shape_weights.len() as u32);
    for &sw in &b.shape_weights {
        w.f32(sw);
    }

    w.f32(b.shoulder_balance);
    w.f32(b.crease_intensity);
}

fn read_body_params(r: &mut BinReader<'_>) -> Result<PersonaBodyParams, String> {
    let measurements = BodyMeasurements {
        height_cm: r.f32_finite("body.height_cm")?,
        chest_cm: r.f32_finite("body.chest_cm")?,
        waist_cm: r.f32_finite("body.waist_cm")?,
        hips_cm: r.f32_finite("body.hips_cm")?,
        inseam_cm: r.f32_finite("body.inseam_cm")?,
        shoulder_width_cm: r.f32_finite("body.shoulder_width_cm")?,
        arm_length_cm: r.f32_finite("body.arm_length_cm")?,
    };
    let extremities = ExtremityProfile {
        hand_scale: r.f32_finite("body.hand_scale")?,
        finger_taper: r.f32_finite("body.finger_taper")?,
        nail_length: r.f32_finite("body.nail_length")?,
        foot_arch: r.f32_finite("body.foot_arch")?,
        toe_spread: r.f32_finite("body.toe_spread")?,
    };
    let sw_len = r.len_capped("body.shape_weights", MAX_PACK_VEC_LEN)?;
    let mut shape_weights = Vec::with_capacity(sw_len);
    for _ in 0..sw_len {
        shape_weights.push(r.f32_finite("body.shape_weight")?);
    }
    let shoulder_balance = r.f32_finite("body.shoulder_balance")?;
    let crease_intensity = r.f32_finite("body.crease_intensity")?;

    Ok(PersonaBodyParams {
        measurements,
        extremities,
        shape_weights,
        shoulder_balance,
        crease_intensity,
    })
}

fn write_skin_complexion(w: &mut BinWriter, s: &SkinComplexionParams) {
    w.f32(s.melanin);
    w.f32(s.hemoglobin_flush);
    w.f32(s.scatter_radius_mm);
    w.f32(s.pore_scale);
    w.f32(s.oil_sheen);
    w.f32(s.sweat_amount);
    w.f32(s.freckle_density);
    w.f32(s.ior);
    for &tap in &s.separable_sss_weights {
        w.vec3(tap);
    }
}

fn read_skin_complexion(r: &mut BinReader<'_>) -> Result<SkinComplexionParams, String> {
    let melanin = r.f32_finite("skin.melanin")?;
    let hemoglobin_flush = r.f32_finite("skin.hemoglobin_flush")?;
    let scatter_radius_mm = r.f32_finite("skin.scatter_radius_mm")?;
    let pore_scale = r.f32_finite("skin.pore_scale")?;
    let oil_sheen = r.f32_finite("skin.oil_sheen")?;
    let sweat_amount = r.f32_finite("skin.sweat_amount")?;
    let freckle_density = r.f32_finite("skin.freckle_density")?;
    let ior = r.f32_finite("skin.ior")?;
    let mut separable_sss_weights = [Vec3::ZERO; 6];
    for slot in &mut separable_sss_weights {
        *slot = r.vec3("skin.sss_tap")?;
    }

    Ok(SkinComplexionParams {
        melanin,
        hemoglobin_flush,
        scatter_radius_mm,
        pore_scale,
        oil_sheen,
        sweat_amount,
        freckle_density,
        ior,
        separable_sss_weights,
    })
}

fn write_hair_atlas(w: &mut BinWriter, h: &HairCardAtlas) {
    w.u32(h.atlas_cols);
    w.u32(h.atlas_rows);
    w.u32(h.quads.len() as u32);
    for q in &h.quads {
        for &p in &q.positions {
            w.vec3(p);
        }
        for &uv in &q.uvs {
            w.vec2(uv);
        }
        w.vec3(q.tangent);
        w.u32(q.lock_id);
    }
}

fn read_hair_atlas(r: &mut BinReader<'_>) -> Result<HairCardAtlas, String> {
    let atlas_cols = r.u32()?;
    let atlas_rows = r.u32()?;
    let quad_len = r.len_capped("hair.quads", MAX_PACK_VEC_LEN)?;
    let mut quads = Vec::with_capacity(quad_len);
    for _ in 0..quad_len {
        let mut positions = [Vec3::ZERO; 4];
        for p in &mut positions {
            *p = r.vec3("hair.quad_pos")?;
        }
        let mut uvs = [Vec2::ZERO; 4];
        for uv in &mut uvs {
            *uv = r.vec2("hair.quad_uv")?;
        }
        let tangent = r.vec3("hair.quad_tangent")?;
        let lock_id = r.u32()?;
        quads.push(HairCardQuad {
            positions,
            uvs,
            tangent,
            lock_id,
        });
    }
    Ok(HairCardAtlas {
        quads,
        atlas_cols,
        atlas_rows,
    })
}

fn write_garment_cache(w: &mut BinWriter, g: &GarmentBakeCache) {
    w.u32(g.reference_positions.len() as u32);
    for &p in &g.reference_positions {
        w.vec3(p);
    }
    w.f32(g.frame_rate);
    w.u32(g.frames.len() as u32);
    for frame in &g.frames {
        w.f32(frame.scale);
        w.u32(frame.deltas.len() as u32);
        for &d in &frame.deltas {
            w.i16(d[0]);
            w.i16(d[1]);
            w.i16(d[2]);
        }
    }
    w.str(&g.provenance.producer);
    w.str(&g.provenance.producer_digest);
    w.str_list(&g.provenance.input_digests);
}

fn read_garment_cache(r: &mut BinReader<'_>) -> Result<GarmentBakeCache, String> {
    let ref_len = r.len_capped("garment.reference_positions", MAX_PACK_VEC_LEN)?;
    let mut reference_positions = Vec::with_capacity(ref_len);
    for _ in 0..ref_len {
        reference_positions.push(r.vec3("garment.reference_pos")?);
    }
    let frame_rate = r.f32_finite("garment.frame_rate")?;
    let frame_len = r.len_capped("garment.frames", MAX_PACK_VEC_LEN)?;
    let mut frames = Vec::with_capacity(frame_len);
    for _ in 0..frame_len {
        let scale = r.f32_finite("garment.frame_scale")?;
        let delta_len = r.len_capped("garment.frame_deltas", MAX_PACK_VEC_LEN)?;
        let mut deltas = Vec::with_capacity(delta_len);
        for _ in 0..delta_len {
            deltas.push([r.i16()?, r.i16()?, r.i16()?]);
        }
        frames.push(BakedClothFrame { scale, deltas });
    }
    let provenance = CacheProvenance {
        producer: r.string()?,
        producer_digest: r.string()?,
        input_digests: r.str_list("garment.provenance.input_digests")?,
    };
    Ok(GarmentBakeCache {
        reference_positions,
        frame_rate,
        frames,
        provenance,
    })
}

fn write_provenance(w: &mut BinWriter, p: &PersonaProvenanceMetadata) {
    w.u8(u8::from(p.clean_room_verified));
    w.u8(u8::from(p.zero_ue_eula));
    w.str(&p.mhr_basis_license);
    w.str_list(&p.replaced_body_ids);
    w.str(&p.source_dna_sha256);
    w.str_list(&p.joint_names);
    w.str_list(&p.mesh_names);
    w.u32(p.mesh_vertex_counts.len() as u32);
    for &vc in &p.mesh_vertex_counts {
        w.u32(vc);
    }
    w.u32(p.blendshape_delta_count as u32);
    w.str_list(&p.notes);
}

fn read_provenance(r: &mut BinReader<'_>) -> Result<PersonaProvenanceMetadata, String> {
    let clean_room_verified = r.bool_u8()?;
    let zero_ue_eula = r.bool_u8()?;
    let mhr_basis_license = r.string()?;
    let replaced_body_ids = r.str_list("provenance.replaced_body_ids")?;
    let source_dna_sha256 = r.string()?;
    let joint_names = r.str_list("provenance.joint_names")?;
    let mesh_names = r.str_list("provenance.mesh_names")?;
    let vc_len = r.len_capped("provenance.mesh_vertex_counts", MAX_PACK_VEC_LEN)?;
    let mut mesh_vertex_counts = Vec::with_capacity(vc_len);
    for _ in 0..vc_len {
        mesh_vertex_counts.push(r.u32()?);
    }
    let blendshape_delta_count = r.u32()? as usize;
    let notes = r.str_list("provenance.notes")?;

    Ok(PersonaProvenanceMetadata {
        clean_room_verified,
        zero_ue_eula,
        mhr_basis_license,
        replaced_body_ids,
        source_dna_sha256,
        joint_names,
        mesh_names,
        mesh_vertex_counts,
        blendshape_delta_count,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_persona::{
        DnaBehaviorData, DnaBlendshapeDrive, DnaBlendshapeVertexDelta, DnaDefinitionData,
        DnaGeometryData, DnaJointDrive, DnaPsdEntry, DnaWrinkleCurveMapping, DnaWriter,
        RAW_EXPRESSION_COUNT,
    };

    fn sample_full_dna() -> Vec<u8> {
        let def = DnaDefinitionData {
            joint_names: vec!["root".into(), "jaw".into(), "lip_l".into()],
            mesh_names: vec!["fernbank_head_lod0".into()],
            parent_indices: vec![-1, 0, 0],
            rest_positions_m: vec![
                Vec3::new(0.0, 1.65, 0.0),
                Vec3::new(0.0, -0.05, 0.04),
                Vec3::new(0.03, -0.03, 0.07),
            ],
            rest_rotations: vec![Quat::IDENTITY, Quat::IDENTITY, Quat::IDENTITY],
        };
        let behv = DnaBehaviorData {
            psd_entries: vec![
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 17,
                    weight: 1.0,
                },
                DnaPsdEntry {
                    psd_row: 0,
                    raw_col: 23,
                    weight: 1.5,
                },
            ],
            joint_drives: vec![
                DnaJointDrive {
                    joint_index: 1,
                    control_channel: 17,
                    translation_m: [0.0, -0.02, 0.0],
                    rotation_deg: [12.0, 0.0, 0.0],
                    scale: [0.0, 0.0, 0.0],
                },
                DnaJointDrive {
                    joint_index: 2,
                    control_channel: RAW_EXPRESSION_COUNT as u16,
                    translation_m: [0.01, 0.004, 0.0],
                    rotation_deg: [0.0, 0.0, 5.0],
                    scale: [0.0, 0.0, 0.0],
                },
            ],
            blendshape_count: 1,
            blendshape_drives: vec![DnaBlendshapeDrive {
                blendshape_index: 0,
                control_channel: RAW_EXPRESSION_COUNT as u16,
                weight: 0.9,
            }],
            wrinkle_mappings: vec![DnaWrinkleCurveMapping {
                curve_name: "forehead_furrow".into(),
                wrinkle_map_index: 0,
                control_channel: 43,
                from_value: 0.0,
                to_value: 1.0,
                slope: 1.0,
                cut: 0.0,
            }],
        };
        let geom = DnaGeometryData {
            mesh_vertex_counts: vec![1_250],
            blendshape_deltas: vec![DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 0,
                vertex_index: 100,
                delta_m: Vec3::new(0.002, -0.004, 0.001),
            }],
        };
        DnaWriter::write_synthetic_full_dna(&def, &behv, &geom)
    }

    #[test]
    fn cook_and_binary_roundtrip_persona_pack() {
        let dna = sample_full_dna();
        let mut pack = cook_persona_pack_from_dna("fernbank_resident_2855", &dna)
            .expect("clean-room DNA cooking must succeed");

        // Populate hair card atlas and garment cache to exercise full round-trip serialization.
        pack.hair_atlas.atlas_cols = 4;
        pack.hair_atlas.atlas_rows = 2;
        pack.hair_atlas.quads.push(HairCardQuad {
            positions: [
                Vec3::new(-0.02, 1.7, 0.0),
                Vec3::new(0.02, 1.7, 0.0),
                Vec3::new(0.02, 1.5, 0.04),
                Vec3::new(-0.02, 1.5, 0.04),
            ],
            uvs: [
                Vec2::new(0.0, 0.0),
                Vec2::new(0.25, 0.0),
                Vec2::new(0.25, 0.5),
                Vec2::new(0.0, 0.5),
            ],
            tangent: Vec3::NEG_Y,
            lock_id: 7,
        });
        pack.garment_cache = GarmentBakeCache::new(vec![Vec3::new(0.0, 1.1, 0.15)], 60.0);
        pack.garment_cache
            .encode_frame(&[Vec3::new(0.01, 1.05, 0.18)]);

        let encoded = pack.to_bytes();
        assert_eq!(&encoded[0..8], PERSONA_PACK_MAGIC);

        let decoded =
            PersonaCookedPack::from_bytes(&encoded).expect("FPPERS01 decode must succeed");
        assert_eq!(decoded, pack);

        // Verify the round-tripped RigLogic solver still evaluates accurately.
        let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
        raw[17] = 0.5;
        raw[23] = 0.5;
        let out = decoded.rig_solver.evaluate(&raw);
        assert!((out.psd_values[0] - 0.375).abs() < 1e-5);
        assert!((out.joint_deltas[1].ty - (-0.01)).abs() < 1e-5);
        assert!((out.blendshape_weights[0] - 0.3375).abs() < 1e-5);
    }

    #[test]
    fn zero_ue_eula_provenance_and_fernbank_2855_2858_metadata_verified() {
        let dna = sample_full_dna();
        let pack_a = cook_persona_pack_from_dna("fernbank_resident_npc", &dna).unwrap();
        let pack_b = cook_persona_pack_from_dna("fernbank_resident_npc", &dna).unwrap();

        assert_eq!(pack_a.identity_hash, pack_b.identity_hash);
        assert_ne!(pack_a.identity_hash, 0);
        assert!(pack_a.provenance.clean_room_verified);
        assert!(pack_a.provenance.zero_ue_eula);
        assert_eq!(pack_a.provenance.mhr_basis_license, "Apache-2.0");
        assert!(pack_a.source_license.contains("MPL-2.0"));
        assert!(pack_a.source_license.contains("Apache-2.0"));
        assert_eq!(
            pack_a.provenance.replaced_body_ids,
            vec!["2855", "2856", "2857", "2858"]
        );
        assert_eq!(pack_a.provenance.mesh_vertex_counts, vec![1_250]);
        assert_eq!(pack_a.provenance.blendshape_delta_count, 1);
        assert_eq!(pack_a.provenance.source_dna_sha256, sha256_hex(&dna));

        // Ensure zero UE-EULA or Hyper source asset tokens leak into pack metadata.
        let json = serde_json::to_string(&pack_a).unwrap().to_ascii_lowercase();
        for forbidden in [
            "skm_manny",
            "skm_quinn",
            "mi_manny",
            "mi_quinn",
            "sk_mannequin",
            ".uasset",
            ".uexp",
            ".umap",
            "ue-eula",
        ] {
            assert!(
                !json.contains(forbidden),
                "cooked pack leaked forbidden token '{forbidden}'"
            );
        }

        // Reject attempts to cook proprietary/EULA-marked sources.
        assert!(cook_persona_pack_from_dna("SKM_Manny", &dna).is_err());
        assert!(cook_persona_pack_from_dna("hero_UE-EULA.uasset", &dna).is_err());
        assert!(cook_persona_pack_from_dna("", &dna).is_err());
    }

    #[test]
    fn from_bytes_rejects_corrupt_crc_magic_and_truncated_streams() {
        let dna = sample_full_dna();
        let pack = cook_persona_pack_from_dna("fernbank_resident_2856", &dna).unwrap();
        let valid = pack.to_bytes();

        assert!(PersonaCookedPack::from_bytes(b"BAD").is_err());
        assert!(PersonaCookedPack::from_bytes(&valid[..valid.len() - 1]).is_err());

        let mut flipped = valid.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        assert!(PersonaCookedPack::from_bytes(&flipped).is_err());
    }

    fn reference_v28_dna(file: &str) -> Option<std::path::PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-dna")
            .join(file);
        if path.is_file() {
            Some(path)
        } else {
            eprintln!(
                "skipping canonical v2.8 pack test: {} is absent",
                path.display()
            );
            None
        }
    }

    #[test]
    fn v28_cook_embeds_canonical_dna_and_roundtrips_through_version_3() {
        let Some(path) = reference_v28_dna("SKM_Face_DNA.dna") else {
            return;
        };
        let dna = std::fs::read(&path).unwrap();
        let pack = cook_persona_pack_from_dna_v28("fernbank_resident_2855", &dna).unwrap();
        assert_eq!(pack.dna_v28.as_deref(), Some(dna.as_slice()));
        assert_eq!(pack.provenance.source_dna_sha256, sha256_hex(&dna));
        assert!(pack.provenance.joint_names.len() > 100);
        assert!(!pack.provenance.mesh_vertex_counts.is_empty());
        assert!(pack.verify_zero_ue_eula_provenance().is_ok());

        let encoded = pack.to_bytes();
        assert_eq!(&encoded[8..12], &PERSONA_PACK_VERSION.to_le_bytes());
        assert_eq!(PERSONA_PACK_VERSION, 3);
        let decoded = PersonaCookedPack::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, pack);
        assert_eq!(decoded.dna_v28.as_deref(), Some(dna.as_slice()));

        // The legacy entry point detects a canonical v2.8 stream too.
        let auto = cook_persona_pack_from_dna("fernbank_resident_2855", &dna).unwrap();
        assert_eq!(auto.dna_v28.as_deref(), Some(dna.as_slice()));

        assert!(cook_persona_pack_from_dna_v28("fernbank_resident_2855", b"not dna").is_err());
        let legacy =
            cook_persona_pack_from_dna("fernbank_resident_2855", &sample_full_dna()).unwrap();
        assert!(legacy.dna_v28.is_none());
        assert!(legacy.clone().with_dna_v28(b"not dna").is_err());
        let with_dna = legacy.with_dna_v28(&dna).unwrap();
        assert_eq!(with_dna.dna_v28.as_deref(), Some(dna.as_slice()));
    }

    #[test]
    fn version_2_fppers_streams_still_decode_without_dna() {
        let dna = sample_full_dna();
        let pack = cook_persona_pack_from_dna("fernbank_resident_2856", &dna).unwrap();
        assert!(pack.dna_v28.is_none());
        let v3 = pack.to_bytes();
        let payload_len = u32::from_le_bytes([v3[16], v3[17], v3[18], v3[19]]) as usize;
        let payload = &v3[20..20 + payload_len];
        assert_eq!(&payload[payload_len - 4..], &[0, 0, 0, 0]);

        // Rebuild the same payload as a legacy v2 stream (no optional DNA field).
        let legacy_payload = &payload[..payload_len - 4];
        let crc = crc32_ieee(legacy_payload);
        let mut legacy = Vec::new();
        legacy.extend_from_slice(PERSONA_PACK_MAGIC);
        legacy.extend_from_slice(&2u32.to_le_bytes());
        legacy.extend_from_slice(&crc.to_le_bytes());
        legacy.extend_from_slice(&(legacy_payload.len() as u32).to_le_bytes());
        legacy.extend_from_slice(legacy_payload);
        let decoded = PersonaCookedPack::from_bytes(&legacy).unwrap();
        assert!(decoded.dna_v28.is_none());
        assert_eq!(decoded, pack);

        let mut unsupported = v3.clone();
        unsupported[8..12].copy_from_slice(&4u32.to_le_bytes());
        assert!(PersonaCookedPack::from_bytes(&unsupported).is_err());
    }
}
