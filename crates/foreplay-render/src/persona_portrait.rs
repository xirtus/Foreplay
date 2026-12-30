// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shared Persona library portrait pipeline for Studio and offline captures.

use bevy_math::{Vec2, Vec3};
use foreplay_core::metahuman_contextual::FacsControl;
use foreplay_eyes::{Eye, EyeAnatomy, EyeSurface, IrisRecipe, Pigment, ScleraRecipe, UvLayout};
use foreplay_persona::{
    HairStrand, HairVolumeVoxelGrid, PersonaLodTier, RAW_EXPRESSION_COUNT, SkinComplexionParams,
    SkinOpticsVertex,
    face_curves,
    face_library::{PersonaFaceId, PersonaFaceMesh, mesh_normals},
    mouth::{MouthMaterial, MouthMesh, MouthRig, mouth_depth},
    skin_microdetail::{SkinPoreMaps, SkinPoreProfile},
};

use crate::{
    WgpuRenderDevice,
    persona_gpu::{
        PersonaAuthoredSkinChannels, PersonaCharacterSubmesh, PersonaGpuFrameDispatch,
        PersonaMeshInput, PersonaStudioLightingOverride,
    },
};

const MAP_SIZE: u32 = 1024;
const EYE_SIZE: u32 = 512;
const MOUTH_ENAMEL_W: u32 = 256;
const MOUTH_ENAMEL_H: u32 = 64;
const MOUTH_GUM_W: u32 = 128;
const MOUTH_GUM_H: u32 = 64;
const MOUTH_TONGUE_SIZE: u32 = 128;
const MOUTH_CAVITY_SIZE: u32 = 64;
/// Matches `EYE_LIMBUS_R = 0.49` in `persona_skin_eye_gpu.rs` mapped through `u = 0.5 + 0.5 * n.x`.
const EYE_LIMBUS_UV: f32 = 0.245;
/// Matches `pupil_r = mix(0.08, 0.32, 0.22) = 0.1328` scaled to the 12 mm schematic globe.
const EYE_PUPIL_RADIUS_MM: f32 = 1.59;

/// Curated lighting presets for portrait look-development captures and Studio previews.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PortraitLookdevPreset {
    /// Default camera-anchored studio three-point rig (identical to `render_library_face`).
    #[default]
    StudioNeutral,
    /// Warm 45° key light with cool fill and gentle rim separation.
    RembrandtWarm,
    /// High-contrast side-back rim drama over an obsidian studio backdrop.
    RimDrama,
    /// Soft high-key daylight balance with lifted cool fill.
    DaylightSoft,
}

impl PortraitLookdevPreset {
    pub const ALL: [Self; 4] = [
        Self::StudioNeutral,
        Self::RembrandtWarm,
        Self::RimDrama,
        Self::DaylightSoft,
    ];

    pub const fn lighting_override(self) -> Option<PersonaStudioLightingOverride> {
        match self {
            Self::StudioNeutral => None,
            Self::RembrandtWarm => Some(PersonaStudioLightingOverride {
                key_direction: [0.62, 0.56, 0.55],
                key_intensity: 3.35,
                key_color: [1.0, 0.87, 0.72],
                fill_direction: [-0.68, 0.12, 0.72],
                fill_intensity: 0.52,
                fill_color: [0.62, 0.74, 0.96],
                rim_direction: [-0.45, 0.50, -0.74],
                rim_intensity: 1.75,
                rim_color: [1.0, 0.91, 0.80],
                ambient_scale: 0.72,
                exposure: 1.12,
                black_background: false,
            }),
            Self::RimDrama => Some(PersonaStudioLightingOverride {
                key_direction: [0.78, 0.34, 0.52],
                key_intensity: 2.15,
                key_color: [0.95, 0.92, 0.90],
                fill_direction: [-0.82, 0.08, 0.56],
                fill_intensity: 0.34,
                fill_color: [0.42, 0.58, 0.92],
                rim_direction: [-0.52, 0.44, -0.73],
                rim_intensity: 3.60,
                rim_color: [0.78, 0.88, 1.0],
                ambient_scale: 0.45,
                exposure: 1.18,
                black_background: true,
            }),
            Self::DaylightSoft => Some(PersonaStudioLightingOverride {
                key_direction: [0.28, 0.72, 0.64],
                key_intensity: 2.60,
                key_color: [1.0, 0.99, 0.96],
                fill_direction: [-0.42, 0.40, 0.81],
                fill_intensity: 1.45,
                fill_color: [0.84, 0.91, 1.0],
                rim_direction: [0.0, 0.55, -0.84],
                rim_intensity: 1.20,
                rim_color: [0.90, 0.95, 1.0],
                ambient_scale: 1.25,
                exposure: 1.05,
                black_background: false,
            }),
        }
    }
}

struct SkinMaterial {
    albedo: Vec<u8>,
    pores: SkinPoreMaps,
    fuzz: Vec<u8>,
    mean_free_path: Vec<u8>,
    eye_albedo: Vec<u8>,
}

struct MouthMaterialTex {
    albedo: Vec<u8>,
    srmf: Vec<u8>,
    width: u32,
    height: u32,
}

struct MouthMaterialSet {
    enamel: MouthMaterialTex,
    gum: MouthMaterialTex,
    tongue: MouthMaterialTex,
    cavity: MouthMaterialTex,
}

impl MouthMaterialSet {
    fn for_material(&self, mat: MouthMaterial) -> &MouthMaterialTex {
        match mat {
            MouthMaterial::Enamel => &self.enamel,
            MouthMaterial::Gum => &self.gum,
            MouthMaterial::Tongue => &self.tongue,
            MouthMaterial::Cavity => &self.cavity,
        }
    }
}

fn mouth_materials() -> &'static MouthMaterialSet {
    static MOUTH_MATS: std::sync::OnceLock<MouthMaterialSet> = std::sync::OnceLock::new();
    MOUTH_MATS.get_or_init(build_mouth_materials)
}

struct AnatomicalMouthCache {
    mean_cm: Vec<Vec3>,
    rigs: [std::sync::OnceLock<MouthRig>; 3],
}

fn anatomical_mouth_cache() -> &'static AnatomicalMouthCache {
    static CACHE: std::sync::OnceLock<AnatomicalMouthCache> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let mean_cm = PersonaFaceMesh::rest_positions()
            .iter()
            .map(|p| *p * 100.0)
            .collect();
        AnatomicalMouthCache {
            mean_cm,
            rigs: [const { std::sync::OnceLock::new() }; 3],
        }
    })
}

fn pose_anatomical_mouth(
    identity: PersonaFaceId,
    face: &PersonaFaceMesh,
    weights: &[f32; RAW_EXPRESSION_COUNT],
) -> MouthMesh {
    let cache = anatomical_mouth_cache();
    let rig = cache.rigs[identity as usize].get_or_init(|| {
        let neutral = [0.0; RAW_EXPRESSION_COUNT];
        let calm = PersonaFaceMesh::evaluate(identity, &neutral);
        MouthRig::new(&cache.mean_cm).seated(&cache.mean_cm, &calm.positions)
    });
    let muscles = face_curves::muscles(|name| {
        FacsControl::from_name(name)
            .and_then(|c| weights.get(c.index()).copied())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0)
    });
    rig.pose_tongue(&cache.mean_cm, &face.positions, &muscles)
}

/// Expression-driven dynamic micro-wrinkle strain channels derived from FACS weights.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ExpressionStrain {
    /// Horizontal forehead furrows driven by brow elevation and wide eyes.
    brow_up: f32,
    /// Vertical glabellar "11" creases driven by brow depression / corrugator.
    frown: f32,
    /// Lateral canthal crow's-feet driven by eye/cheek squint and smiling.
    crows_feet: f32,
    /// Nasolabial fold deepening driven by smile, cheek raise, sneer, and lip lift.
    nasolabial: f32,
}

impl ExpressionStrain {
    fn from_weights(weights: &[f32; RAW_EXPRESSION_COUNT]) -> Self {
        let w = |control: FacsControl| -> f32 {
            let v = weights[control.index()];
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let brow_outer = 0.5 * (w(FacsControl::BrowOuterUpLeft) + w(FacsControl::BrowOuterUpRight));
        let eye_wide = 0.5 * (w(FacsControl::EyeWideLeft) + w(FacsControl::EyeWideRight));
        let brow_down = 0.5 * (w(FacsControl::BrowDownLeft) + w(FacsControl::BrowDownRight));
        let sneer = 0.5 * (w(FacsControl::NoseSneerLeft) + w(FacsControl::NoseSneerRight));
        let eye_squint = 0.5 * (w(FacsControl::EyeSquintLeft) + w(FacsControl::EyeSquintRight));
        let cheek_squint =
            0.5 * (w(FacsControl::CheekSquintLeft) + w(FacsControl::CheekSquintRight));
        let smile = 0.5 * (w(FacsControl::MouthSmileLeft) + w(FacsControl::MouthSmileRight));
        let upper_up =
            0.5 * (w(FacsControl::MouthUpperUpLeft) + w(FacsControl::MouthUpperUpRight));
        Self {
            brow_up: w(FacsControl::BrowInnerUp)
                .max(brow_outer)
                .max(0.35 * eye_wide)
                .clamp(0.0, 1.0),
            frown: brow_down.max(0.45 * sneer).clamp(0.0, 1.0),
            crows_feet: eye_squint
                .max(0.80 * cheek_squint)
                .max(0.60 * smile)
                .clamp(0.0, 1.0),
            nasolabial: smile
                .max(0.85 * cheek_squint)
                .max(0.75 * sneer)
                .max(0.55 * upper_up)
                .clamp(0.0, 1.0),
        }
    }

    fn is_neutral(self) -> bool {
        self.brow_up < 0.005
            && self.frown < 0.005
            && self.crows_feet < 0.005
            && self.nasolabial < 0.005
    }
}

fn library_material(identity: PersonaFaceId, look: &PortraitLook) -> &'static SkinMaterial {
    static MATERIALS: [std::sync::OnceLock<SkinMaterial>; 3] =
        [const { std::sync::OnceLock::new() }; 3];
    MATERIALS[identity as usize].get_or_init(|| {
        let (albedo, mask, base_srmf, fuzz, mean_free_path) = skin_layers(identity, look);
        // Scale pore cell grid proportionally with MAP_SIZE (512 -> 1024, 75 -> 150)
        // so physical texel pitch stays ~6.8 px and pore relief remains anatomically fine.
        let pores = SkinPoreProfile {
            seed: look.seed,
            cells: [150, 150],
            depth: 0.033,
            ..Default::default()
        }
        .bake(MAP_SIZE, MAP_SIZE, Some(&mask), Some(&base_srmf))
        .expect("valid library pore recipe and texture sizes");
        let eye_albedo = eye_texture(identity, look.seed);
        SkinMaterial {
            albedo,
            pores,
            fuzz,
            mean_free_path,
            eye_albedo,
        }
    })
}

/// Renders a live library identity with the current expression and complexion.
pub fn render_library_face(
    gpu: &WgpuRenderDevice,
    identity: PersonaFaceId,
    weights: &[f32; RAW_EXPRESSION_COUNT],
    complexion: &SkinComplexionParams,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    render_library_face_with_lookdev(
        gpu,
        identity,
        weights,
        complexion,
        width,
        height,
        PortraitLookdevPreset::StudioNeutral,
    )
}

/// Renders a live library identity with an explicit [`PortraitLookdevPreset`].
pub fn render_library_face_with_lookdev(
    gpu: &WgpuRenderDevice,
    identity: PersonaFaceId,
    weights: &[f32; RAW_EXPRESSION_COUNT],
    complexion: &SkinComplexionParams,
    width: u32,
    height: u32,
    preset: PortraitLookdevPreset,
) -> Result<Vec<u8>, String> {
    let face = PersonaFaceMesh::evaluate(identity, weights);
    let look = PortraitLook::new(identity);
    let material = library_material(identity, &look);
    let strain = ExpressionStrain::from_weights(weights);
    let dynamic_skin = if strain.is_neutral() {
        None
    } else {
        Some(apply_expression_wrinkles(
            &material.albedo,
            &material.pores.normal_rgba,
            &material.pores.srmf_rgba,
            strain,
            look.seed,
        ))
    };
    let (face_albedo, face_normal, face_srmf) = match &dynamic_skin {
        Some((albedo, normal, srmf)) => (albedo.as_slice(), normal.as_slice(), srmf.as_slice()),
        None => (
            material.albedo.as_slice(),
            material.pores.normal_rgba.as_slice(),
            material.pores.srmf_rgba.as_slice(),
        ),
    };
    let face_indices = if weights[FacsControl::JawOpen.index()].max(0.0) > 0.01
        || weights[FacsControl::MouthSmileLeft.index()].max(0.0) > 0.05
        || weights[FacsControl::MouthSmileRight.index()].max(0.0) > 0.05
    {
        face_indices_open_mouth(face.indices)
    } else {
        face.indices
    };
    let face_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &face.positions,
            normals: &face.normals,
            uvs: face.uvs,
            indices: face_indices,
            albedo_rgba: Some((face_albedo, MAP_SIZE, MAP_SIZE)),
            normal_rgba: Some((face_normal, MAP_SIZE, MAP_SIZE)),
            srmf_rgba: Some((face_srmf, MAP_SIZE, MAP_SIZE)),
            authored_skin: Some(PersonaAuthoredSkinChannels {
                metallic_rgba: None,
                fuzz_rgba: Some((&material.fuzz, MAP_SIZE, MAP_SIZE)),
                mean_free_path_rgba: Some((&material.mean_free_path, MAP_SIZE, MAP_SIZE)),
            }),
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };

    let eyes = eyes();
    let eye_surface = [76, 113, 255, 104];
    let mut submeshes = vec![face_submesh];
    for globe in &eyes {
        let mut eye = globe.submesh(
            Some((&material.eye_albedo, EYE_SIZE, EYE_SIZE)),
            Some((&eye_surface, 1, 1)),
        );
        eye.is_eye = true;
        submeshes.push(eye);
    }
    let mouth_mesh = pose_anatomical_mouth(identity, &face, weights);
    let mouth_parts = split_mouth_surfaces(&mouth_mesh);
    let mouth_mats = mouth_materials();
    for (mat, surface) in &mouth_parts {
        if surface.indices.is_empty() {
            continue;
        }
        let tex = mouth_mats.for_material(*mat);
        submeshes.push(surface.submesh(
            Some((&tex.albedo, tex.width, tex.height)),
            Some((&tex.srmf, tex.width, tex.height)),
        ));
    }
    // The portrait texture already carries each identity's baseline pigment.
    // Preserve the Studio slider's offset from that baseline.
    let mut textured_skin = *complexion;
    textured_skin.melanin =
        (0.24 + complexion.melanin - identity.complexion().melanin).clamp(0.0, 1.0);
    let strands = groom(&face, &look);
    let volume = HairVolumeVoxelGrid::from_strands(&strands, [12, 14, 12], 0.016, 1.5, 8.0);
    let mut dispatch = PersonaGpuFrameDispatch::from_persona(
        &textured_skin,
        PersonaLodTier::HeroLod0,
        &optics(&face),
        &[],
    )
    .with_hero_strands(strands, Some(volume));
    dispatch.hero_strand_radii_m = [0.00001, 0.00007];
    dispatch.hair_sheen.base_color = look.hair;
    dispatch.eye_iris_rgb = Some(look.iris.map(|v| (v / 255.0).powf(2.2) * 1.15));
    dispatch.hair_sheen.dual_lobe_gain = 0.26;
    dispatch.hair_sheen.roughness_longitudinal = 0.40;
    dispatch.hair_sheen.roughness_azimuthal = 0.49;
    match preset.lighting_override() {
        Some(lighting) => {
            gpu.render_persona_comparison_with_lighting_rgba(&dispatch, &submeshes, width, height, &lighting)
        }
        None => gpu.render_persona_comparison_rgba(&dispatch, &submeshes, width, height),
    }
}

/// Draws clay geometry with the same portrait camera and lights as Studio.
pub fn render_comparison_clay(
    gpu: &WgpuRenderDevice,
    positions: &[Vec3],
    indices: &[u32],
    size: u32,
) -> Result<Vec<u8>, String> {
    if positions.is_empty()
        || indices.is_empty()
        || indices.len() % 3 != 0
        || indices.iter().any(|&i| i as usize >= positions.len())
    {
        return Err("Invalid clay mesh topology".into());
    }
    let normals = mesh_normals(positions, indices);
    let uvs = positions
        .iter()
        .map(|p| Vec2::new(p.x * 4.0 + 0.5, p.y * 4.0))
        .collect::<Vec<_>>();
    let clay = [156, 158, 162, 255];
    let clay_srmf = [112, 184, 255, 0];
    let mesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions,
            normals: &normals,
            uvs: &uvs,
            indices,
            albedo_rgba: Some((&clay, 1, 1)),
            normal_rgba: None,
            srmf_rgba: Some((&clay_srmf, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };
    let dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams {
            melanin: 0.24,
            hemoglobin_flush: 0.0,
            oil_sheen: 0.0,
            pore_scale: 0.0,
            scatter_radius_mm: 0.06,
            freckle_density: 0.0,
            ..Default::default()
        },
        PersonaLodTier::HeroLod0,
        &[],
        &[],
    );
    gpu.render_persona_comparison_rgba(&dispatch, &[mesh], size, size)
}

pub fn render_library_clay(
    gpu: &WgpuRenderDevice,
    identity: PersonaFaceId,
    weights: &[f32; RAW_EXPRESSION_COUNT],
    size: u32,
) -> Result<Vec<u8>, String> {
    let face = PersonaFaceMesh::evaluate(identity, weights);
    let mouth_mesh = pose_anatomical_mouth(identity, &face, weights);
    let mouth_parts = split_mouth_surfaces(&mouth_mesh);
    let base_indices = if weights[FacsControl::JawOpen.index()].max(0.0) > 0.01
        || weights[FacsControl::MouthSmileLeft.index()].max(0.0) > 0.05
        || weights[FacsControl::MouthSmileRight.index()].max(0.0) > 0.05
    {
        face_indices_open_mouth(face.indices)
    } else {
        face.indices
    };
    let mut positions = face.positions;
    let mut indices = base_indices.to_vec();
    for part in eyes()
        .into_iter()
        .chain(mouth_parts.into_iter().map(|(_, s)| s))
    {
        let offset = positions.len() as u32;
        positions.extend(part.vertices);
        indices.extend(part.indices.into_iter().map(|i| i + offset));
    }
    render_comparison_clay(gpu, &positions, &indices, size)
}

struct PortraitLook {
    skin: [f32; 3],
    lip: [f32; 3],
    hair: Vec3,
    iris: [f32; 3],
    shirt: [f32; 3],
    beard: f32,
    hair_length: f32,
    hairline: f32,
    seed: u32,
}

impl PortraitLook {
    fn new(id: PersonaFaceId) -> Self {
        let (skin, lip, hair, iris, shirt, beard, hair_length, hairline, seed) = match id {
            PersonaFaceId::Dario => (
                [185., 129., 103.],
                [137., 70., 64.],
                [0.083, 0.055, 0.037],
                [79., 56., 33.],
                [44., 59., 63.],
                0.74,
                0.032,
                1.660,
                748,
            ),
            PersonaFaceId::Ellis => (
                [210., 158., 141.],
                [161., 93., 90.],
                [0.21, 0.124, 0.084],
                [77., 101., 100.],
                [60., 59., 67.],
                0.25,
                0.028,
                1.667,
                1807,
            ),
            PersonaFaceId::Malik => (
                [162., 120., 104.],
                [113., 57., 57.],
                [0.037, 0.026, 0.023],
                [63., 43., 29.],
                [54., 64., 55.],
                0.44,
                0.010,
                1.650,
                629,
            ),
        };
        Self {
            skin,
            lip,
            hair: Vec3::from_array(hair),
            iris,
            shirt,
            beard,
            hair_length,
            hairline,
            seed,
        }
    }
}

fn skin_layers(
    identity: PersonaFaceId,
    look: &PortraitLook,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let texels = (MAP_SIZE * MAP_SIZE) as usize;
    let mut color = Vec::with_capacity(texels * 4);
    let mut mask = Vec::with_capacity(texels);
    let mut srmf = Vec::with_capacity(texels * 4);
    let mut fuzz = Vec::with_capacity(texels * 4);
    let mut mfp = Vec::with_capacity(texels * 4);
    for j in 0..MAP_SIZE {
        let y = 1.75 - (j as f32 + 0.5) / MAP_SIZE as f32 * 0.405;
        for i in 0..MAP_SIZE {
            let x = ((i as f32 + 0.5) / MAP_SIZE as f32 - 0.5) / 3.55;
            let ax = x.abs();
            let dx = x * 1_000.;
            let dy = y * 1_000.;
            let grain = hash(i, j, look.seed);
            let macro_noise = noise(dx * 0.09, dy * 0.09, look.seed);
            let cheek = falloff(ax - 0.053, y - 1.584, 0.026, 0.024);
            let under_eye = falloff(ax - 0.033, y - 1.602, 0.023, 0.012);
            let eye_span =
                smoothstep(0.014, 0.021, ax) * (1.0 - smoothstep(0.043, 0.052, ax));
            let upper_lid_y = 1.626 + 0.0038 * (1.0 - ((ax - 0.032) / 0.014).powi(2));
            let lower_lid_y = 1.6172 - 0.0020 * (1.0 - ((ax - 0.032) / 0.014).powi(2));
            let lid_crease_y = 1.6305 + 0.0038 * (1.0 - ((ax - 0.032) / 0.015).powi(2));
            let lid_crease = falloff(0.0, y - lid_crease_y, 1.0, 0.0021) * eye_span;
            let lashline_ao = (falloff(0.0, y - upper_lid_y, 1.0, 0.0018)
                + 0.55 * falloff(0.0, y - lower_lid_y, 1.0, 0.0024)
                + 0.25 * falloff(ax - 0.032, y - 1.618, 0.016, 0.0052))
            .min(1.0)
                * eye_span;
            let ear = falloff(ax - 0.082, y - 1.595, 0.012, 0.043);
            let nose = falloff(x, y - 1.585, 0.018, 0.023);
            let nose_wings = falloff(ax - 0.015, y - 1.576, 0.0085, 0.0095);
            let nose_tip = falloff(x, y - 1.579, 0.0095, 0.0095);
            let jaw = falloff(ax - 0.048, y - 1.530, 0.028, 0.026);
            let brow_bone = falloff(ax - 0.032, y - 1.640, 0.034, 0.011);
            let chin = falloff(x, y - 1.522, 0.020, 0.014);
            let lip =
                falloff(x, y - (1.555 - 0.004 * (ax / 0.034).min(1.0)), 0.027, 0.008).powf(1.45);
            let beard = (falloff(x, y - 1.528, 0.065, 0.025) * 0.67
                + falloff(x, y - 1.566, 0.026, 0.008) * 0.48)
                * look.beard
                * (1.0 - lip);
            let brow_center = 1.635 + 0.007 * (1.0 - ((ax - 0.038) / 0.030).powi(2));
            let brow = falloff(ax - 0.035, y - brow_center, 0.021, 0.0029)
                * (0.58 + 0.42 * noise(dx * 0.7, dy * 0.24, look.seed ^ 0x43));
            let scalp_root = look.hairline + 0.067 * ax + (macro_noise - 0.5) * 0.003;
            let scalp = smoothstep(scalp_root, scalp_root + 0.022, y) * (0.88 + 0.12 * grain);
            let collar_y = 1.447 + 0.028 * smoothstep(0.026, 0.107, ax);
            let fabric = 1.0 - smoothstep(collar_y - 0.0016, collar_y + 0.0016, y);
            let rib = falloff(0.0, y - (collar_y - 0.003), 1.0, 0.0038);
            let source = surface_sample(identity, x, y);
            let freckle = ((grain - 0.968) * 440.0).max(0.0)
                * (0.52 * cheek + 0.70 * nose)
                * if look.seed == 1807 { 1.0 } else { 0.26 };
            for channel in 0..3 {
                let mut c = look.skin[channel] + (macro_noise - 0.5) * 12.0 + (grain - 0.5) * 4.0;
                c += [8.0, -7.0, -6.0][channel] * (cheek + ear + nose) * 0.8;
                c += [-3.0, -7.0, -6.0][channel] * under_eye;
                c -= 17.0 * beard + (18.0 * beard + freckle) * grain;
                c = c + (look.lip[channel] - c) * lip * 0.75;
                let brow_color = if look.seed == 1807 {
                    [100.0, 62.0, 43.0]
                } else {
                    [63.0, 45.0, 35.0]
                };
                c += (brow_color[channel] - c) * brow * 0.47;
                c += (source.0[channel] - c) * source.1;
                let orbital_depth = (0.10 * lid_crease + 0.13 * lashline_ao).min(0.14);
                c *= 1.0 - orbital_depth * [0.88, 1.0, 1.04][channel];
                let scalp_color = 255.0 * look.hair[channel].powf(0.48) * 0.68;
                c += (scalp_color - c) * scalp;
                c += (look.shirt[channel] - c + (grain - 0.5) * 8.0 - rib * 5.0) * fabric;
                color.push(c.clamp(0.0, 255.0).round() as u8);
            }
            color.push(255);
            let skin_live = (1.0 - fabric) * (1.0 - scalp);
            mask.push((255.0 * (1.0 - fabric) * (1.0 - 0.65 * lip)).round() as u8);
            srmf.extend([
                (104.0 + 25.0 * nose - 54.0 * fabric) as u8,
                (153.0 - 32.0 * nose - 21.0 * lip + 55.0 * fabric + 13.0 * beard) as u8,
                (251.0 - 10.0 * under_eye - 28.0 * lid_crease - 38.0 * lashline_ao)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (128.0 + 46.0 * cheek + 42.0 * ear - 124.0 * fabric) as u8,
            ]);
            // Vellus peach-fuzz (linear R): higher on cheeks, jaw, and ear rims; low on nose tip and lips.
            let peach = (0.30 + 0.42 * cheek + 0.34 * jaw + 0.38 * ear)
                * (1.0 - 0.88 * nose_tip)
                * (1.0 - 0.94 * lip)
                * (1.0 - 0.60 * brow)
                * skin_live;
            let fuzz_u8 = (peach.clamp(0.0, 0.92) * 255.0).round() as u8;
            fuzz.extend([fuzz_u8, fuzz_u8, fuzz_u8, 255]);
            // Subsurface mean free path (linear RGB): deeper warm scatter on ears/cheeks/nose-wings,
            // shallower on brow bone and chin, zero on clothing/scalp.
            let scatter_boost = 0.62 + 0.30 * ear + 0.22 * cheek + 0.26 * nose_wings + 0.14 * lip
                - 0.20 * brow_bone
                - 0.16 * chin;
            let mfp_scale = scatter_boost.clamp(0.32, 1.0) * skin_live;
            mfp.extend([
                (mfp_scale * 255.0).round() as u8,
                (mfp_scale * 0.78 * 255.0).round() as u8,
                (mfp_scale * 0.68 * 255.0).round() as u8,
                255,
            ]);
        }
    }
    (color, mask, srmf, fuzz, mfp)
}

// Project the original concept sheet into the bust's frontal UV chart.
// The mask leaves eyelids, teeth, hair, ears and the neck to their 3D materials.
fn surface_sample(identity: PersonaFaceId, x: f32, y: f32) -> ([f32; 3], f32) {
    static REFERENCE: std::sync::OnceLock<image::RgbImage> = std::sync::OnceLock::new();
    let ax = x.abs();
    let face = (1.0 - smoothstep(0.052, 0.076, ax))
        * smoothstep(1.501, 1.524, y)
        * (1.0 - smoothstep(1.649, 1.669, y));
    let eyes = falloff(ax - 0.032, y - 1.624, 0.026, 0.011);
    let brows = falloff(ax - 0.033, y - 1.638, 0.027, 0.0069);
    let weight = 0.82 * face * (1.0 - eyes.max(brows).min(1.0)).powi(3);
    if weight < 0.001 {
        return ([0.0; 3], 0.0);
    }
    let image = REFERENCE.get_or_init(|| {
        image::load_from_memory(include_bytes!("../data/persona/surface-reference.jpg"))
            .expect("valid embedded portrait reference")
            .into_rgb8()
    });
    let panel = image.width() / 3;
    let offset = panel * identity as u32;
    let sx = (0.502 + x * 2.88) * panel as f32;
    let sy = (0.391 + (1.6235 - y) * 2.90) * image.height() as f32;
    let (x0, y0) = (sx.floor() as u32, sy.floor() as u32);
    let (tx, ty) = (sx.fract(), sy.fract());
    let mut rgb = [0.0; 3];
    let offset_rgb = match identity {
        PersonaFaceId::Dario => [22.0, 16.0, 13.0],
        PersonaFaceId::Ellis => [18.0, 14.0, 13.0],
        PersonaFaceId::Malik => [25.0, 22.0, 20.0],
    };
    for i in 0..3 {
        let sample = |x, y| f32::from(image.get_pixel(offset + x, y).0[i]);
        let top = sample(x0, y0) * (1.0 - tx) + tx * sample(x0 + 1, y0);
        let bottom = sample(x0, y0 + 1) * (1.0 - tx) + tx * sample(x0 + 1, y0 + 1);
        rgb[i] = top * (1.0 - ty) + bottom * ty + offset_rgb[i];
    }
    (rgb, weight)
}

#[derive(Default)]
struct Surface {
    vertices: Vec<Vec3>,
    normals: Vec<Vec3>,
    uv: Vec<Vec2>,
    indices: Vec<u32>,
}

impl Surface {
    fn submesh<'a>(
        &'a self,
        albedo_rgba: Option<(&'a [u8], u32, u32)>,
        srmf_rgba: Option<(&'a [u8], u32, u32)>,
    ) -> PersonaCharacterSubmesh<'a> {
        PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &self.vertices,
                normals: &self.normals,
                uvs: &self.uv,
                indices: &self.indices,
                albedo_rgba,
                srmf_rgba,
                normal_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0; 4],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }
    }
}

fn eyes() -> [Surface; 2] {
    [-1.0, 1.0].map(|side| {
        ellipsoid(
            Vec3::new(side * 0.0315, 1.6235, 0.1095),
            Vec3::new(0.0122, 0.0117, 0.0120),
            32,
            1.0,
        )
    })
}

/// Strips the stitched inner-lip seam triangles from `bust.pfb` when the mouth parts.
///
/// The closed MHR bust seals the lip seam with ~88 sub-2 mm triangles (`z < 13.65 cm`)
/// that stretch >1.5x to ~3 cm when `JawOpen` fires, occluding `MouthRig` behind a
/// vertical curtain of skin. Zero outer-lip triangles are removed.
fn face_indices_open_mouth(indices: &[u32]) -> &'static [u32] {
    static OPEN_INDICES: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    OPEN_INDICES.get_or_init(|| {
        let rest = PersonaFaceMesh::rest_positions();
        let neutral = [0.0; RAW_EXPRESSION_COUNT];
        let mut jaw_w = neutral;
        jaw_w[FacsControl::JawOpen.index()] = 1.0;
        let base = PersonaFaceMesh::evaluate(PersonaFaceId::Dario, &neutral);
        let open = PersonaFaceMesh::evaluate(PersonaFaceId::Dario, &jaw_w);
        let max_edge = |pts: &[Vec3], a: usize, b: usize, c: usize| {
            pts[a]
                .distance(pts[b])
                .max(pts[b].distance(pts[c]))
                .max(pts[c].distance(pts[a]))
        };
        let mut out = Vec::with_capacity(indices.len());
        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let center = (rest[a] + rest[b] + rest[c]) / 3.0;
            let in_seam =
                center.x.abs() < 0.036 && (1.540..1.568).contains(&center.y) && center.z < 0.138;
            let lr = max_edge(&base.positions, a, b, c);
            let lo = max_edge(&open.positions, a, b, c);
            if !(in_seam && lo > lr * 1.5 && (lo - lr) > 0.002) {
                out.extend_from_slice(tri);
            }
        }
        out
    })
}

fn split_mouth_surfaces(mouth: &MouthMesh) -> Vec<(MouthMaterial, Surface)> {
    const ORDER: [MouthMaterial; 4] = [
        MouthMaterial::Cavity,
        MouthMaterial::Gum,
        MouthMaterial::Tongue,
        MouthMaterial::Enamel,
    ];
    let mut buckets: [Surface; 4] = Default::default();
    let mut remap: [Vec<u32>; 4] = std::array::from_fn(|_| vec![u32::MAX; mouth.positions.len()]);
    for (tri, &mat) in mouth.indices.iter().zip(&mouth.material) {
        let slot = match mat {
            MouthMaterial::Cavity => 0,
            MouthMaterial::Gum => 1,
            MouthMaterial::Tongue => 2,
            MouthMaterial::Enamel => 3,
        };
        let surface = &mut buckets[slot];
        let map = &mut remap[slot];
        for &src_idx in tri {
            let src = src_idx as usize;
            let dst = if map[src] == u32::MAX {
                let id = surface.vertices.len() as u32;
                let rest = mouth.rest_cm[src];
                let depth = mouth_depth(rest);
                let uv = match mat {
                    MouthMaterial::Enamel => Vec2::new(depth, mouth.edge[src].clamp(0.0, 1.0)),
                    MouthMaterial::Gum => {
                        Vec2::new(depth, ((rest.y - 154.6) / 2.2).clamp(0.0, 1.0))
                    }
                    MouthMaterial::Tongue => {
                        Vec2::new(((rest.x / 2.1) * 0.5 + 0.5).clamp(0.0, 1.0), depth)
                    }
                    MouthMaterial::Cavity => {
                        Vec2::new(depth, ((rest.y - 153.7) / 3.8).clamp(0.0, 1.0))
                    }
                };
                surface.vertices.push(mouth.positions[src]);
                surface.normals.push(mouth.normals[src]);
                surface.uv.push(uv);
                map[src] = id;
                id
            } else {
                map[src]
            };
            surface.indices.push(dst);
        }
    }
    ORDER
        .into_iter()
        .zip(buckets)
        .filter(|(_, surface)| !surface.indices.is_empty())
        .collect()
}

fn ellipsoid(center: Vec3, radii: Vec3, steps: u32, power: f32) -> Surface {
    let mut mesh = Surface {
        vertices: Vec::new(),
        normals: Vec::new(),
        uv: Vec::new(),
        indices: Vec::new(),
    };
    for y in 0..=steps {
        let polar = std::f32::consts::PI * y as f32 / steps as f32;
        let (sin_p, cos_p) = polar.sin_cos();
        for x in 0..=steps {
            let (sin_a, cos_a) = (std::f32::consts::TAU * x as f32 / steps as f32).sin_cos();
            let n = Vec3::new(sin_a * sin_p, cos_a * sin_p, cos_p);
            let shape = n.signum() * n.abs().powf(power);
            mesh.vertices.push(center + shape * radii);
            mesh.normals.push((n / radii).normalize_or(Vec3::Z));
            mesh.uv.push(Vec2::new(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5));
            if x > 0 && y > 0 {
                let d = y * (steps + 1) + x;
                let c = d - 1;
                let b = d - steps - 1;
                let a = b - 1;
                mesh.indices.extend([a, b, c, b, d, c]);
            }
        }
    }
    if power != 1.0 {
        mesh.normals = foreplay_persona::face_library::mesh_normals(&mesh.vertices, &mesh.indices);
    }
    mesh
}

fn eye_texture(identity: PersonaFaceId, seed: u32) -> Vec<u8> {
    // Tune melanin/lipochrome per library identity: Dario rich warm chestnut,
    // Ellis natural hazel-green, Malik deep espresso with legible stromal depth.
    let (inner, outer, light) = match identity {
        PersonaFaceId::Dario => (Pigment::new(2.7, 1.6), Pigment::new(2.2, 1.2), false),
        PersonaFaceId::Ellis => (Pigment::new(1.42, 1.85), Pigment::new(0.92, 0.78), true),
        PersonaFaceId::Malik => (Pigment::new(4.1, 0.7), Pigment::new(3.5, 0.45), false),
    };
    let anatomy = EyeAnatomy {
        pupil_radius: EYE_PUPIL_RADIUS_MM,
        ..EyeAnatomy::default()
    };
    let iris = IrisRecipe {
        inner,
        outer,
        cells: None,
        collarette: 0.32,
        fibres: 3400,
        crypts: if light { 20 } else { 14 },
        furrows: if light { 4 } else { 6 },
        freckles: if light { 2 } else { 1 },
        root_ring: if light { 0.90 } else { 0.72 },
        arcus: 0.0,
        relief: 1.0,
        seed: seed ^ 0x1e5e,
    };
    let sclera = ScleraRecipe {
        age: 30.0,
        redness: 0.38,
        vessels: 140,
        tint: Vec3::ONE,
        seed: seed ^ 0xa11,
    };
    let mut eye = Eye::new(anatomy, &iris, &sclera);
    // Avoid baking duplicate upper-lid shadow or painted catchlight; `fs_persona_eye`
    // renders dynamic lid cast shadows, orbital AO, and a studio softbox catchlight.
    eye.surface = EyeSurface {
        lid_shadow_top: 1.1,
        catchlight: None,
        ..EyeSurface::default()
    };
    let layout = UvLayout {
        centre: [0.5, 0.5],
        limbus_uv: EYE_LIMBUS_UV,
        flip_u: false,
        v_down: true,
    };
    eye.bake(&layout, EYE_SIZE, 1.0).albedo
}

fn build_mouth_materials() -> MouthMaterialSet {
    // Enamel: u = mouth_depth (0 front incisors -> 1 back molars), v = edge (0 incisal -> 1 gumline).
    let mut enamel_albedo = Vec::with_capacity((MOUTH_ENAMEL_W * MOUTH_ENAMEL_H * 4) as usize);
    let mut enamel_srmf = Vec::with_capacity((MOUTH_ENAMEL_W * MOUTH_ENAMEL_H * 4) as usize);
    for j in 0..MOUTH_ENAMEL_H {
        let edge = (j as f32 + 0.5) / MOUTH_ENAMEL_H as f32;
        let incisal = 1.0 - smoothstep(0.02, 0.14, edge);
        let cervical = smoothstep(0.70, 1.0, edge);
        let gum_ao = 1.0 - 0.16 * smoothstep(0.84, 1.0, edge);
        for i in 0..MOUTH_ENAMEL_W {
            let depth = (i as f32 + 0.5) / MOUTH_ENAMEL_W as f32;
            let reach = 1.0 - 0.86 * depth;
            let perikymata = (noise(depth * 26.0, edge * 36.0, 913) - 0.5) * 7.0;
            // Warm ivory body, cooler translucent incisal edge, yellower dentine cervix.
            let mut r = 218.0 + (200.0 - 218.0) * cervical + (154.0 - 218.0) * incisal + perikymata;
            let mut g =
                207.0 + (179.0 - 207.0) * cervical + (160.0 - 207.0) * incisal + perikymata * 0.9;
            let mut b =
                184.0 + (142.0 - 184.0) * cervical + (170.0 - 184.0) * incisal + perikymata * 0.8;
            let shade = reach * gum_ao;
            r *= shade;
            g *= shade;
            b *= shade;
            enamel_albedo.extend([
                r.clamp(0.0, 255.0).round() as u8,
                g.clamp(0.0, 255.0).round() as u8,
                b.clamp(0.0, 255.0).round() as u8,
                255,
            ]);
            let spec = (206.0 - 28.0 * cervical) * (1.0 - 0.72 * depth);
            let rough = 36.0 + 18.0 * cervical + 24.0 * depth;
            let ao = (0.98 * gum_ao * (1.0 - 0.55 * depth)) * 255.0;
            enamel_srmf.extend([
                spec.clamp(0.0, 255.0).round() as u8,
                rough.clamp(0.0, 255.0).round() as u8,
                ao.clamp(0.0, 255.0).round() as u8,
                22,
            ]);
        }
    }

    // Wet pink gingiva: u = mouth_depth, v = vertical gum-band variation.
    let mut gum_albedo = Vec::with_capacity((MOUTH_GUM_W * MOUTH_GUM_H * 4) as usize);
    let mut gum_srmf = Vec::with_capacity((MOUTH_GUM_W * MOUTH_GUM_H * 4) as usize);
    for j in 0..MOUTH_GUM_H {
        let v = (j as f32 + 0.5) / MOUTH_GUM_H as f32;
        for i in 0..MOUTH_GUM_W {
            let depth = (i as f32 + 0.5) / MOUTH_GUM_W as f32;
            let capillary = noise(depth * 24.0, v * 18.0, 977);
            let reach = 1.0 - 0.82 * depth;
            let r = (174.0 + 20.0 * capillary) * reach;
            let g = (84.0 + 10.0 * capillary) * reach * (1.0 - 0.20 * depth);
            let b = (86.0 + 8.0 * capillary) * reach * (1.0 - 0.16 * depth);
            gum_albedo.extend([
                r.clamp(0.0, 255.0).round() as u8,
                g.clamp(0.0, 255.0).round() as u8,
                b.clamp(0.0, 255.0).round() as u8,
                255,
            ]);
            let spec = 178.0 * (1.0 - 0.72 * depth);
            let rough = 68.0 + 28.0 * depth;
            let ao = (0.90 * (1.0 - 0.58 * depth)) * 255.0;
            gum_srmf.extend([
                spec.clamp(0.0, 255.0).round() as u8,
                rough.clamp(0.0, 255.0).round() as u8,
                ao.clamp(0.0, 255.0).round() as u8,
                195,
            ]);
        }
    }

    // Tongue: u = lateral (0.5 midline sulcus), v = mouth_depth (0 tip -> 1 root).
    let mut tongue_albedo = Vec::with_capacity((MOUTH_TONGUE_SIZE * MOUTH_TONGUE_SIZE * 4) as usize);
    let mut tongue_srmf = Vec::with_capacity((MOUTH_TONGUE_SIZE * MOUTH_TONGUE_SIZE * 4) as usize);
    for j in 0..MOUTH_TONGUE_SIZE {
        let depth = (j as f32 + 0.5) / MOUTH_TONGUE_SIZE as f32;
        let reach = 1.0 - 0.74 * depth;
        let tip_glow = 1.0 - smoothstep(0.0, 0.35, depth);
        for i in 0..MOUTH_TONGUE_SIZE {
            let u = (i as f32 + 0.5) / MOUTH_TONGUE_SIZE as f32;
            let sulcus = (-(u - 0.5).powi(2) / 0.0065).exp() * (1.0 - 0.5 * tip_glow);
            let papillae = noise(u * 48.0, depth * 56.0, 0x70e9) * 0.65
                + noise(u * 96.0, depth * 112.0, 0x70ea) * 0.35;
            let shade = reach * (1.0 - 0.24 * sulcus);
            let r = (168.0 + 18.0 * tip_glow + 22.0 * (papillae - 0.5)) * shade;
            let g = (82.0 + 12.0 * tip_glow + 12.0 * (papillae - 0.5)) * shade;
            let b = (84.0 + 10.0 * tip_glow + 12.0 * (papillae - 0.5)) * shade;
            tongue_albedo.extend([
                r.clamp(0.0, 255.0).round() as u8,
                g.clamp(0.0, 255.0).round() as u8,
                b.clamp(0.0, 255.0).round() as u8,
                255,
            ]);
            let spec = (122.0 - 30.0 * sulcus) * (1.0 - 0.65 * depth);
            let rough = 104.0 + 26.0 * (1.0 - papillae) + 28.0 * sulcus;
            let ao = ((0.92 - 0.26 * sulcus) * (1.0 - 0.45 * depth)) * 255.0;
            tongue_srmf.extend([
                spec.clamp(0.0, 255.0).round() as u8,
                rough.clamp(0.0, 255.0).round() as u8,
                ao.clamp(0.0, 255.0).round() as u8,
                210,
            ]);
        }
    }

    // Oral cavity: deep dark warm crimson walls receding near-black into the throat.
    let mut cavity_albedo = Vec::with_capacity((MOUTH_CAVITY_SIZE * MOUTH_CAVITY_SIZE * 4) as usize);
    let mut cavity_srmf = Vec::with_capacity((MOUTH_CAVITY_SIZE * MOUTH_CAVITY_SIZE * 4) as usize);
    for j in 0..MOUTH_CAVITY_SIZE {
        let v = (j as f32 + 0.5) / MOUTH_CAVITY_SIZE as f32;
        let palate_lift = 0.80 + 0.28 * v;
        for i in 0..MOUTH_CAVITY_SIZE {
            let depth = (i as f32 + 0.5) / MOUTH_CAVITY_SIZE as f32;
            let reach = 1.0 - 0.88 * depth;
            let r = 64.0 * reach * palate_lift;
            let g = 14.0 * reach * palate_lift;
            let b = 15.0 * reach * palate_lift;
            cavity_albedo.extend([
                r.clamp(0.0, 255.0).round() as u8,
                g.clamp(0.0, 255.0).round() as u8,
                b.clamp(0.0, 255.0).round() as u8,
                255,
            ]);
            let spec = 62.0 * (1.0 - 0.78 * depth);
            let rough = 128.0 + 40.0 * depth;
            let ao = (0.62 * (1.0 - 0.72 * depth)) * 255.0;
            cavity_srmf.extend([
                spec.clamp(0.0, 255.0).round() as u8,
                rough.clamp(0.0, 255.0).round() as u8,
                ao.clamp(0.0, 255.0).round() as u8,
                180,
            ]);
        }
    }

    MouthMaterialSet {
        enamel: MouthMaterialTex {
            albedo: enamel_albedo,
            srmf: enamel_srmf,
            width: MOUTH_ENAMEL_W,
            height: MOUTH_ENAMEL_H,
        },
        gum: MouthMaterialTex {
            albedo: gum_albedo,
            srmf: gum_srmf,
            width: MOUTH_GUM_W,
            height: MOUTH_GUM_H,
        },
        tongue: MouthMaterialTex {
            albedo: tongue_albedo,
            srmf: tongue_srmf,
            width: MOUTH_TONGUE_SIZE,
            height: MOUTH_TONGUE_SIZE,
        },
        cavity: MouthMaterialTex {
            albedo: cavity_albedo,
            srmf: cavity_srmf,
            width: MOUTH_CAVITY_SIZE,
            height: MOUTH_CAVITY_SIZE,
        },
    }
}

/// Evaluates dynamic expression wrinkle relief height (mm, negative in furrows)
/// and furrow darkening mask (`0..1`) at frontal face coordinate `(x, y)` in metres.
fn expression_wrinkle_sample(x: f32, y: f32, strain: ExpressionStrain, seed: u32) -> (f32, f32) {
    let ax = x.abs();
    let mut h = 0.0_f32;
    let mut groove_mask = 0.0_f32;

    // 1. Horizontal forehead furrows driven by brow raise.
    if strain.brow_up > 0.005 && (1.642..=1.682).contains(&y) && ax < 0.056 {
        let env_y = smoothstep(1.642, 1.650, y) * (1.0 - smoothstep(1.673, 1.682, y));
        let env_x = 1.0 - smoothstep(0.036, 0.056, ax);
        let warp = (noise(x * 42.0, y * 18.0, seed ^ 0x31) - 0.5) * 0.0028;
        let arch = 0.0026 * (ax / 0.045).powi(2);
        let phase = (y + arch + warp - 1.650) / 0.0085;
        let crest = 1.0 - (2.0 * (phase - phase.round())).abs();
        let line = smoothstep(0.70 - 0.14 * strain.brow_up, 1.0, crest);
        let broken = 0.55 + 0.45 * smoothstep(0.25, 0.72, noise(x * 85.0, phase.round() * 3.1, seed ^ 0x32));
        let g = line * broken * env_y * env_x * strain.brow_up;
        h -= 0.42 * g;
        groove_mask = groove_mask.max(g);
    }

    // 2. Vertical glabellar "11" frown lines between the brows.
    if strain.frown > 0.005 && (1.630..=1.657).contains(&y) && ax < 0.018 {
        let env_y = smoothstep(1.630, 1.638, y) * (1.0 - smoothstep(1.649, 1.657, y));
        let warp = (noise(x * 20.0, y * 85.0, seed ^ 0x35) - 0.5) * 0.0009;
        let lx = ax + warp;
        let inner = (-(lx - 0.0048).powi(2) / 0.0017_f32.powi(2)).exp();
        let outer = 0.65 * (-(lx - 0.0096).powi(2) / 0.0015_f32.powi(2)).exp();
        let g = (inner + outer).min(1.0) * env_y * strain.frown;
        let mound = (-(lx - 0.0072).powi(2) / 0.0018_f32.powi(2)).exp() * env_y * strain.frown;
        h += 0.14 * mound - 0.48 * g;
        groove_mask = groove_mask.max(g);
    }

    // 3. Crow's-feet radiating from the outer eye corners (±0.045, 1.621).
    if strain.crows_feet > 0.005 && (1.602..=1.640).contains(&y) && (0.041..=0.072).contains(&ax) {
        let dx = ax - 0.0455;
        let dy = y - 1.6210;
        let dist = (dx * dx + dy * dy).sqrt();
        if dx > -0.002 && (0.002..=0.025).contains(&dist) {
            let ang = dy.atan2(dx.max(0.0005));
            let fan_env = 1.0 - smoothstep(0.55, 0.92, ang.abs());
            let rad_env = smoothstep(0.002, 0.006, dist) * (1.0 - smoothstep(0.015, 0.025, dist));
            let warp = (noise(ax * 140.0, y * 140.0, seed ^ 0x41) - 0.5) * 0.25;
            let phase = (ang + warp) / 0.22;
            let line = smoothstep(0.68 - 0.12 * strain.crows_feet, 1.0, 1.0 - (2.0 * (phase - phase.round())).abs());
            let g = line * fan_env * rad_env * strain.crows_feet;
            h -= 0.36 * g;
            groove_mask = groove_mask.max(g);
        }
    }

    // 4. Nasolabial crease deepening from nose wings to mouth corners with raised cheek mound.
    if strain.nasolabial > 0.005 && (1.538..=1.596).contains(&y) && (0.014..=0.042).contains(&ax) {
        let u = ((1.592 - y) / 0.046).clamp(0.0, 1.0);
        let fold_x = 0.0195 + 0.0095 * u + 0.0032 * u * u;
        let d = ax - fold_x;
        let span = smoothstep(1.596, 1.588, y) * smoothstep(1.538, 1.552, y);
        let groove = (-(d / 0.0017).powi(2)).exp();
        let mound = (-((d - 0.0038) / 0.0036).powi(2)).exp();
        let g = groove * span * strain.nasolabial;
        h += 0.18 * mound * span * strain.nasolabial - 0.50 * g;
        groove_mask = groove_mask.max(g);
    }

    (h, groove_mask.clamp(0.0, 1.0))
}

/// Modulates cloned skin albedo, tangent-space normal, and SRMF maps inside facial
/// expression ROIs only, leaving neutral portraits untouched and bit-identical.
fn apply_expression_wrinkles(
    base_albedo: &[u8],
    base_normal: &[u8],
    base_srmf: &[u8],
    strain: ExpressionStrain,
    seed: u32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut albedo = base_albedo.to_vec();
    let mut normal = base_normal.to_vec();
    let mut srmf = base_srmf.to_vec();
    let px_x = (1.0 / (MAP_SIZE as f32 * 3.55)).max(1e-6);
    let px_y = (0.405 / MAP_SIZE as f32).max(1e-6);
    // Heights are in mm and pixel steps `px_x * 1000.0` are in mm; central difference spans 2 px.
    let slope_scale = 0.55;

    let roi_for_y = [
        (1.642_f32, 1.682_f32, 0.056_f32, strain.brow_up > 0.005),
        (1.630_f32, 1.657_f32, 0.018_f32, strain.frown > 0.005),
        (1.602_f32, 1.640_f32, 0.072_f32, strain.crows_feet > 0.005),
        (1.538_f32, 1.596_f32, 0.042_f32, strain.nasolabial > 0.005),
    ];
    let y_to_row = |y: f32| -> u32 {
        (((1.75 - y) / 0.405) * MAP_SIZE as f32)
            .round()
            .clamp(1.0, (MAP_SIZE - 2) as f32) as u32
    };
    let x_to_col = |x: f32| -> u32 {
        ((x * 3.55 + 0.5) * MAP_SIZE as f32)
            .round()
            .clamp(1.0, (MAP_SIZE - 2) as f32) as u32
    };

    for (y_min, y_max, x_abs_max, active) in roi_for_y {
        if !active {
            continue;
        }
        let j0 = y_to_row(y_max);
        let j1 = y_to_row(y_min);
        let i0 = x_to_col(-x_abs_max);
        let i1 = x_to_col(x_abs_max);
        for j in j0..=j1 {
            let y = 1.75 - (j as f32 + 0.5) / MAP_SIZE as f32 * 0.405;
            for i in i0..=i1 {
                let x = ((i as f32 + 0.5) / MAP_SIZE as f32 - 0.5) / 3.55;
                let (h0, groove) = expression_wrinkle_sample(x, y, strain, seed);
                if h0.abs() < 1e-4 && groove < 1e-3 {
                    continue;
                }
                let hx_m = expression_wrinkle_sample(x - px_x, y, strain, seed).0;
                let hx_p = expression_wrinkle_sample(x + px_x, y, strain, seed).0;
                let hy_m = expression_wrinkle_sample(x, y - px_y, strain, seed).0;
                let hy_p = expression_wrinkle_sample(x, y + px_y, strain, seed).0;
                // Height is negative in furrows; match glTF tangent normal sign of SkinPoreProfile::bake.
                let gx = (hx_m - hx_p) * slope_scale / (px_x * 1000.0);
                let gy = (hy_m - hy_p) * slope_scale / (px_y * 1000.0);

                let idx = ((j * MAP_SIZE + i) * 4) as usize;
                let nx = (f32::from(normal[idx]) / 127.5 - 1.0) + gx;
                let ny = (f32::from(normal[idx + 1]) / 127.5 - 1.0) + gy;
                let nz = (f32::from(normal[idx + 2]) / 127.5 - 1.0).max(0.05);
                let inv_len = (nx * nx + ny * ny + nz * nz).sqrt().recip();
                normal[idx] = ((nx * inv_len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                normal[idx + 1] = ((ny * inv_len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                normal[idx + 2] = ((nz * inv_len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;

                let ao_mul = 1.0 - 0.30 * groove;
                srmf[idx] = (f32::from(srmf[idx]) * (1.0 - 0.14 * groove))
                    .round()
                    .clamp(0.0, 255.0) as u8;
                srmf[idx + 1] = (f32::from(srmf[idx + 1]) + 18.0 * groove)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                srmf[idx + 2] = (f32::from(srmf[idx + 2]) * ao_mul)
                    .round()
                    .clamp(0.0, 255.0) as u8;

                // Subtle crevice shading + faint haemoglobin warmth in stressed folds.
                albedo[idx] = (f32::from(albedo[idx]) * (1.0 - 0.06 * groove))
                    .round()
                    .clamp(0.0, 255.0) as u8;
                albedo[idx + 1] = (f32::from(albedo[idx + 1]) * (1.0 - 0.10 * groove))
                    .round()
                    .clamp(0.0, 255.0) as u8;
                albedo[idx + 2] = (f32::from(albedo[idx + 2]) * (1.0 - 0.11 * groove))
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
    (albedo, normal, srmf)
}

fn optics(face: &PersonaFaceMesh) -> Vec<SkinOpticsVertex> {
    face.positions
        .iter()
        .map(|p| {
            let ear = falloff(p.x.abs() - 0.083, p.y - 1.596, 0.012, 0.040);
            SkinOpticsVertex {
                scatter_radius_u8: (108.0 + 66.0 * ear) as u8,
                thickness_u8: (152.0 - 87.0 * ear) as u8,
            }
        })
        .collect()
}

fn groom(face: &PersonaFaceMesh, look: &PortraitLook) -> Vec<HairStrand> {
    let mut strands = Vec::new();
    let base = PersonaFaceMesh::rest_positions();
    for (i, triangle) in face.indices.chunks_exact(3).enumerate() {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|x| x as usize);
        let p = (base[a] + base[b] + base[c]) / 3.0;
        let front = smoothstep(0.025, 0.120, p.z);
        let line = 1.589
            + (look.hairline - 1.589) * front
            + 0.027 * smoothstep(0.050, 0.084, p.x.abs()) * (0.5 + 0.5 * front)
            + (noise(p.x * 135.0, p.z * 150.0, look.seed) - 0.5) * 0.007;
        let is_scalp = p.y > line && (p.x.abs() < 0.077 || p.y > 1.642);
        let brow_y = 1.635 + 0.007 * (1.0 - ((p.x.abs() - 0.038) / 0.030).powi(2));
        let is_brow =
            p.z > 0.104 && (0.016..0.057).contains(&p.x.abs()) && (p.y - brow_y).abs() < 0.0024;
        let lid_y = 1.626 + 0.0038 * (1.0 - ((p.x.abs() - 0.032) / 0.014).powi(2));
        let lower_lid_y = 1.6172 - 0.0020 * (1.0 - ((p.x.abs() - 0.032) / 0.014).powi(2));
        let is_lash =
            p.z > 0.117 && (0.018..0.046).contains(&p.x.abs()) && (p.y - lid_y).abs() < 0.0009;
        let is_lower_lash = !is_lash
            && p.z > 0.116
            && (0.020..0.044).contains(&p.x.abs())
            && (p.y - lower_lid_y).abs() < 0.00075;
        let is_baby_hair = !is_scalp
            && p.z > 0.035
            && (0.044..0.078).contains(&p.x.abs())
            && p.y > line - 0.014
            && p.y <= line;
        let beard_mask = falloff(p.x, p.y - 1.533, 0.064, 0.018)
            * (1.0 - falloff(p.x, p.y - 1.555, 0.030, 0.014));
        let is_stubble = look.seed == 748 && p.z > 0.103 && p.y < 1.557 && beard_mask > 0.19;
        if !is_scalp && !is_brow && !is_lash && !is_lower_lash && !is_baby_hair && !is_stubble {
            continue;
        }
        let area = ((base[b] - base[a]).cross(base[c] - base[a])).length() * 0.5;
        let density = if is_lash {
            1_050_000.0
        } else if is_lower_lash {
            420_000.0
        } else if is_brow {
            840_000.0
        } else if is_baby_hair {
            165_000.0
        } else if is_stubble {
            115_000.0 * beard_mask * look.beard
        } else {
            480_000.0
        };
        let count = (area * density + hash(i as u32, 0, look.seed)).floor() as u32;
        for j in 0..count {
            let u = hash(i as u32, j * 3 + 1, look.seed).sqrt();
            let v = hash(i as u32, j * 3 + 2, look.seed) * u;
            let blend = |s: &[Vec3]| s[a] * (1.0 - u) + s[b] * (u - v) + s[c] * v;
            let root = blend(&face.positions);
            let normal = blend(&face.normals).normalize_or(Vec3::Y);
            let random = hash(i as u32, j * 3 + 3, look.seed);
            let lock = noise(p.x * 95.0, p.z * 112.0, look.seed);
            let flow = if is_lash {
                Vec3::new(p.x.signum() * 0.25, -0.35, 0.85)
            } else if is_lower_lash {
                Vec3::new(p.x.signum() * 0.22, -0.62, 0.76)
            } else if is_stubble {
                Vec3::NEG_Y
            } else if is_brow {
                Vec3::new(p.x.signum(), 0.36 - p.x.abs() * 7.0, 0.04)
            } else if is_baby_hair {
                Vec3::new(p.x.signum() * 0.45, -0.45, -0.77)
            } else {
                match look.seed {
                    748 => Vec3::new(0.28 + random * 0.55, 0.15, -0.70),
                    1807 if p.x < -0.022 => Vec3::new(-0.74, 0.02, -0.66),
                    1807 => Vec3::new(0.83 + random * 0.16, 0.12, -0.58),
                    _ => Vec3::new(0.21 + random * 0.35, 0.04, -0.95),
                }
            };
            let tangent = (flow - normal * flow.dot(normal)).normalize_or(Vec3::NEG_Z);
            let bitangent = normal.cross(tangent);
            let cut = smoothstep(line, line + 0.05, p.y);
            let length = if is_lash {
                0.0020 + 0.00075 * random
            } else if is_lower_lash {
                0.0012 + 0.00045 * random
            } else if is_baby_hair {
                0.0028 + 0.0022 * random
            } else if is_stubble {
                (0.00075 + 0.0013 * random) * look.beard
            } else if is_brow {
                0.0040 + 0.0018 * random
            } else {
                look.hair_length * (0.17 + 0.83 * cut) * (0.70 + 0.30 * random + 0.27 * lock)
            };
            let width = if is_lower_lash || is_baby_hair {
                0.000018
            } else if is_lash || is_stubble {
                0.000025
            } else if is_brow {
                0.000032
            } else {
                0.000033 + 0.000026 * random
            };
            let curl = (random - 0.5) * if look.seed == 748 { 0.71 } else { 0.14 };
            let control_points = (0..=6)
                .map(|step| {
                    let t = step as f32 / 6.0;
                    let lift = if look.seed == 748 && is_scalp {
                        1.48
                    } else {
                        1.0
                    };
                    let (wave, rise) = if is_scalp && look.seed != 1807 {
                        let f = if look.seed == 748 { 5.7 } else { 11.4 };
                        let phase = std::f32::consts::TAU * lock + random * 0.6;
                        (
                            0.27 * ((f * t + phase).sin() - phase.sin()) * t,
                            0.29 * ((f * t + phase).cos() - phase.cos()).abs() * t,
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    root + normal * (0.00021 + length * (t * (0.55 - t * 0.28) * lift + rise))
                        + tangent * (length * t)
                        + bitangent * (length * (curl * (t * 4.9).sin() + wave))
                })
                .collect();
            let tint = if is_baby_hair {
                look.hair * (0.95 + 0.45 * random)
            } else if is_lash || is_lower_lash {
                look.hair * (0.52 + 0.28 * random)
            } else {
                look.hair * (0.75 + 0.55 * random)
            };
            strands.push(HairStrand {
                root_pos: root,
                root_normal: normal,
                control_points,
                widths: vec![
                    width,
                    width,
                    width * 0.90,
                    width * 0.78,
                    width * 0.63,
                    width * 0.41,
                    width * 0.20,
                ],
                tint,
            });
        }
    }
    strands
}

fn hash(x: u32, y: u32, seed: u32) -> f32 {
    let mut v = x.wrapping_mul(0x9e37_79b1) ^ y.wrapping_mul(0x85eb_ca6b) ^ seed;
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    ((v ^ (v >> 16)) >> 8) as f32 / 16_777_216.0
}

fn noise(x: f32, y: f32, seed: u32) -> f32 {
    let a = x.floor() as i32 as u32;
    let b = y.floor() as i32 as u32;
    let tx = smoothstep(0.0, 1.0, x - x.floor());
    let ty = smoothstep(0.0, 1.0, y - y.floor());
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    lerp(
        lerp(hash(a, b, seed), hash(a.wrapping_add(1), b, seed), tx),
        lerp(
            hash(a, b.wrapping_add(1), seed),
            hash(a.wrapping_add(1), b.wrapping_add(1), seed),
            tx,
        ),
        ty,
    )
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let w = ((x - a) / (b - a)).clamp(0.0, 1.0);
    w * w * (3.0 - 2.0 * w)
}

fn falloff(x: f32, y: f32, sx: f32, sy: f32) -> f32 {
    (-(x / sx).powi(2) - (y / sy).powi(2)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_persona::face_library::PersonaFacePose;

    #[test]
    fn portrait_textures_and_mouth_materials_have_expected_resolutions_and_ranges() {
        let mats = mouth_materials();
        assert_eq!(
            mats.enamel.albedo.len(),
            (MOUTH_ENAMEL_W * MOUTH_ENAMEL_H * 4) as usize
        );
        assert_eq!(
            mats.gum.albedo.len(),
            (MOUTH_GUM_W * MOUTH_GUM_H * 4) as usize
        );
        assert_eq!(
            mats.tongue.albedo.len(),
            (MOUTH_TONGUE_SIZE * MOUTH_TONGUE_SIZE * 4) as usize
        );
        assert_eq!(
            mats.cavity.albedo.len(),
            (MOUTH_CAVITY_SIZE * MOUTH_CAVITY_SIZE * 4) as usize
        );
        let px = |t: &MouthMaterialTex, x: u32, y: u32| -> [u8; 4] {
            let i = ((y * t.width + x) * 4) as usize;
            [
                t.albedo[i],
                t.albedo[i + 1],
                t.albedo[i + 2],
                t.albedo[i + 3],
            ]
        };
        let front_enamel = px(&mats.enamel, 8, MOUTH_ENAMEL_H / 2);
        let deep_enamel = px(&mats.enamel, MOUTH_ENAMEL_W - 8, MOUTH_ENAMEL_H / 2);
        assert!(front_enamel[0] > deep_enamel[0] + 100, "enamel recedes with depth");
        let gum_front = px(&mats.gum, 8, MOUTH_GUM_H / 2);
        assert!(
            i32::from(gum_front[0]) - i32::from(gum_front[1]) > 50,
            "front gingiva must be wet pink: {gum_front:?}"
        );
        let tongue_tip = px(&mats.tongue, 24, 8);
        assert!(
            i32::from(tongue_tip[0]) - i32::from(tongue_tip[1]) > 45,
            "tongue tip must be warm rose-pink: {tongue_tip:?}"
        );
        let deep_cavity = px(&mats.cavity, MOUTH_CAVITY_SIZE - 4, MOUTH_CAVITY_SIZE / 2);
        assert!(deep_cavity[0] < 20 && deep_cavity[1] < 10, "deep cavity must stay dark: {deep_cavity:?}");

        let neutral = PersonaFacePose::Neutral.weights();
        let jaw_open = PersonaFacePose::JawOpen.weights();
        let face_neutral = PersonaFaceMesh::evaluate(PersonaFaceId::Ellis, &neutral);
        let face_open = PersonaFaceMesh::evaluate(PersonaFaceId::Ellis, &jaw_open);
        let mouth_neutral = pose_anatomical_mouth(PersonaFaceId::Ellis, &face_neutral, &neutral);
        let mouth_open = pose_anatomical_mouth(PersonaFaceId::Ellis, &face_open, &jaw_open);
        let parts_open = split_mouth_surfaces(&mouth_open);
        assert_eq!(parts_open.len(), 4, "must emit Cavity, Gum, Tongue, Enamel");
        let mean_y = |m: &MouthMesh, target: MouthMaterial| -> f32 {
            let mut sum = 0.0;
            let mut count = 0usize;
            for (tri, &mat) in m.indices.iter().zip(&m.material) {
                if mat != target {
                    continue;
                }
                for &idx in tri {
                    let i = idx as usize;
                    if m.rest_cm[i].y < 155.8 && m.rest_cm[i].z > 11.5 {
                        sum += m.positions[i].y;
                        count += 1;
                    }
                }
            }
            sum / count.max(1) as f32
        };
        assert!(
            mean_y(&mouth_open, MouthMaterial::Enamel) + 0.002 < mean_y(&mouth_neutral, MouthMaterial::Enamel),
            "lower dental arch must drop when jaw opens"
        );

        let look = PortraitLook::new(PersonaFaceId::Ellis);
        let mat = library_material(PersonaFaceId::Ellis, &look);
        assert_eq!(mat.albedo.len(), (MAP_SIZE * MAP_SIZE * 4) as usize);
        assert_eq!(mat.fuzz.len(), (MAP_SIZE * MAP_SIZE * 4) as usize);
        assert_eq!(mat.mean_free_path.len(), (MAP_SIZE * MAP_SIZE * 4) as usize);
        assert_eq!(mat.eye_albedo.len(), (EYE_SIZE * EYE_SIZE * 4) as usize);
        // Center of eye texture must be dark pupil aperture; iris ring must vary across stroma fibres.
        let eye_px = |x: u32, y: u32| -> &[u8] {
            let i = ((y * EYE_SIZE + x) * 4) as usize;
            &mat.eye_albedo[i..i + 4]
        };
        let pupil = eye_px(EYE_SIZE / 2, EYE_SIZE / 2);
        assert!(pupil[0] < 30 && pupil[1] < 30 && pupil[2] < 30, "pupil {pupil:?}");
        let mut iris_min = 255u8;
        let mut iris_max = 0u8;
        for deg in 0..36 {
            let a = (deg as f32) * std::f32::consts::TAU / 36.0;
            let x = (EYE_SIZE as f32 * (0.5 + 0.14 * a.cos())) as u32;
            let y = (EYE_SIZE as f32 * (0.5 + 0.14 * a.sin())) as u32;
            let g = eye_px(x, y)[1];
            iris_min = iris_min.min(g);
            iris_max = iris_max.max(g);
        }
        assert!(
            iris_max.saturating_sub(iris_min) >= 8,
            "grown iris stroma must show angular fibre variation ({iris_min}..{iris_max})"
        );

        let strands = groom(&face_neutral, &look);
        assert!(!strands.is_empty());
        assert_eq!(PortraitLookdevPreset::StudioNeutral.lighting_override(), None);
        for preset in [
            PortraitLookdevPreset::RembrandtWarm,
            PortraitLookdevPreset::RimDrama,
            PortraitLookdevPreset::DaylightSoft,
        ] {
            assert!(preset.lighting_override().is_some());
        }
    }

    #[test]
    fn dynamic_expression_wrinkles_stay_neutral_at_rest_and_modulate_under_facs() {
        let neutral = PersonaFacePose::Neutral.weights();
        assert!(ExpressionStrain::from_weights(&neutral).is_neutral());
        let look = PortraitLook::new(PersonaFaceId::Ellis);
        let mat = library_material(PersonaFaceId::Ellis, &look);

        let mut brow_up = neutral;
        brow_up[FacsControl::BrowInnerUp.index()] = 0.9;
        brow_up[FacsControl::BrowOuterUpLeft.index()] = 0.85;
        brow_up[FacsControl::BrowOuterUpRight.index()] = 0.85;
        let mut frown = neutral;
        frown[FacsControl::BrowDownLeft.index()] = 0.95;
        frown[FacsControl::BrowDownRight.index()] = 0.95;
        let mut smile = PersonaFacePose::Smile.weights();
        smile[FacsControl::EyeSquintLeft.index()] = 0.55;
        smile[FacsControl::EyeSquintRight.index()] = 0.55;

        let roi_contrast = |weights: &[f32; RAW_EXPRESSION_COUNT],
                            y_min: f32,
                            y_max: f32,
                            x_max: f32|
         -> (usize, i32) {
            let strain = ExpressionStrain::from_weights(weights);
            assert!(!strain.is_neutral());
            let (albedo, normal, srmf) = apply_expression_wrinkles(
                &mat.albedo,
                &mat.pores.normal_rgba,
                &mat.pores.srmf_rgba,
                strain,
                look.seed,
            );
            let mut changed_norm = 0usize;
            let mut ao_drop = 0i32;
            let j0 = (((1.75 - y_max) / 0.405) * MAP_SIZE as f32).floor() as u32;
            let j1 = (((1.75 - y_min) / 0.405) * MAP_SIZE as f32).ceil() as u32;
            let i0 = ((-x_max * 3.55 + 0.5) * MAP_SIZE as f32).floor() as u32;
            let i1 = ((x_max * 3.55 + 0.5) * MAP_SIZE as f32).ceil() as u32;
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let idx = ((j * MAP_SIZE + i) * 4) as usize;
                    let dn = (i32::from(normal[idx]) - i32::from(mat.pores.normal_rgba[idx])).abs()
                        + (i32::from(normal[idx + 1]) - i32::from(mat.pores.normal_rgba[idx + 1]))
                            .abs();
                    if dn >= 4 {
                        changed_norm += 1;
                    }
                    ao_drop +=
                        i32::from(mat.pores.srmf_rgba[idx + 2]) - i32::from(srmf[idx + 2]);
                    assert!(albedo[idx] <= mat.albedo[idx] + 1);
                }
            }
            (changed_norm, ao_drop)
        };

        let (fh_n, fh_ao) = roi_contrast(&brow_up, 1.645, 1.678, 0.052);
        let (gl_n, gl_ao) = roi_contrast(&frown, 1.632, 1.655, 0.016);
        let (cf_n, cf_ao) = roi_contrast(&smile, 1.605, 1.638, 0.070);
        let (nl_n, nl_ao) = roi_contrast(&smile, 1.542, 1.594, 0.040);
        assert!(fh_n > 200 && fh_ao > 2000, "forehead furrow contrast {fh_n} / AO {fh_ao}");
        assert!(gl_n > 100 && gl_ao > 1000, "glabellar frown contrast {gl_n} / AO {gl_ao}");
        assert!(cf_n > 100 && cf_ao > 1000, "crow's-feet contrast {cf_n} / AO {cf_ao}");
        assert!(nl_n > 200 && nl_ao > 2000, "nasolabial crease contrast {nl_n} / AO {nl_ao}");
    }

    #[test]
    fn open_mouth_renders_distinct_oral_cavity_teeth_and_tongue_pixels() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        if gpu.device().is_none() {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal device must be available");
            }
            return;
        }
        let neutral = PersonaFacePose::Neutral.weights();
        let mut speech_ah = neutral;
        speech_ah[FacsControl::JawOpen.index()] = 0.85;
        speech_ah[FacsControl::TongueOut.index()] = 0.25;
        let id = PersonaFaceId::Ellis;
        let size = 512u32;
        let a = render_library_face(&gpu, id, &neutral, &id.complexion(), size, size)
            .expect("neutral render succeeds");
        let b = render_library_face(&gpu, id, &speech_ah, &id.complexion(), size, size)
            .expect("speech ah render succeeds");

        // Compare mouth ROI pixels (centre of bust around stomion).
        let mut mouth_delta_px = 0usize;
        let mut bright_enamel_px = 0usize;
        let mut dark_cavity_px = 0usize;
        let mut rose_tongue_px = 0usize;
        for y in (size * 52 / 100)..(size * 68 / 100) {
            for x in (size * 38 / 100)..(size * 62 / 100) {
                let i = ((y * size + x) * 4) as usize;
                let dr = (i32::from(a[i]) - i32::from(b[i])).abs();
                let dg = (i32::from(a[i + 1]) - i32::from(b[i + 1])).abs();
                let db = (i32::from(a[i + 2]) - i32::from(b[i + 2])).abs();
                if dr + dg + db > 30 {
                    mouth_delta_px += 1;
                }
                let (r, g, bl) = (b[i], b[i + 1], b[i + 2]);
                if r > 150 && g > 140 && bl > 120 && r.abs_diff(g) < 30 {
                    bright_enamel_px += 1;
                }
                if r < 65 && g < 35 && bl < 35 {
                    dark_cavity_px += 1;
                }
                if r > 85 && i32::from(r) - i32::from(g) > 30 && g < 120 {
                    rose_tongue_px += 1;
                }
            }
        }
        println!(
            "mouth ROI open delta={mouth_delta_px} enamel={bright_enamel_px} cavity={dark_cavity_px} tongue={rose_tongue_px}"
        );
        assert!(mouth_delta_px > 200, "open mouth must change ROI pixels ({mouth_delta_px})");
        assert!(
            bright_enamel_px > 20 || dark_cavity_px > 40,
            "open mouth must show enamel ({bright_enamel_px}) or dark oral cavity ({dark_cavity_px})"
        );
        assert!(rose_tongue_px > 20, "open mouth must show rose tongue/mucosa ({rose_tongue_px})");
    }

    #[test]
    fn capture_expression_proofs_when_env_set() {
        let Some(out_dir) = std::env::var_os("FP_EXPRESSION_PROOF_OUT") else {
            return;
        };
        let out_dir = std::path::PathBuf::from(out_dir);
        std::fs::create_dir_all(&out_dir).expect("create expression proof dir");
        let gpu = WgpuRenderDevice::new_or_fallback();
        assert!(
            gpu.device().is_some() || !cfg!(target_os = "macos"),
            "macOS Metal device must be available for expression proofs"
        );
        if gpu.device().is_none() {
            return;
        }
        let id = PersonaFaceId::Ellis;
        let neutral = PersonaFacePose::Neutral.weights();

        let mut big_smile = neutral;
        big_smile[FacsControl::MouthSmileLeft.index()] = 0.95;
        big_smile[FacsControl::MouthSmileRight.index()] = 0.92;
        big_smile[FacsControl::CheekSquintLeft.index()] = 0.65;
        big_smile[FacsControl::CheekSquintRight.index()] = 0.62;
        big_smile[FacsControl::EyeSquintLeft.index()] = 0.45;
        big_smile[FacsControl::EyeSquintRight.index()] = 0.45;
        big_smile[FacsControl::JawOpen.index()] = 0.35;
        big_smile[FacsControl::MouthUpperUpLeft.index()] = 0.35;
        big_smile[FacsControl::MouthUpperUpRight.index()] = 0.35;

        let mut surprise = neutral;
        surprise[FacsControl::BrowInnerUp.index()] = 0.90;
        surprise[FacsControl::BrowOuterUpLeft.index()] = 0.85;
        surprise[FacsControl::BrowOuterUpRight.index()] = 0.85;
        surprise[FacsControl::EyeWideLeft.index()] = 0.70;
        surprise[FacsControl::EyeWideRight.index()] = 0.70;
        surprise[FacsControl::JawOpen.index()] = 0.72;

        let mut speech_ah = neutral;
        speech_ah[FacsControl::JawOpen.index()] = 0.85;
        speech_ah[FacsControl::TongueOut.index()] = 0.25;
        speech_ah[FacsControl::MouthLowerDownLeft.index()] = 0.45;
        speech_ah[FacsControl::MouthLowerDownRight.index()] = 0.45;
        speech_ah[FacsControl::BrowDownLeft.index()] = 0.35;
        speech_ah[FacsControl::BrowDownRight.index()] = 0.35;
        speech_ah[FacsControl::MouthSmileLeft.index()] = 0.20;
        speech_ah[FacsControl::MouthSmileRight.index()] = 0.20;

        for (label, weights) in [
            ("neutral", neutral),
            ("big_smile", big_smile),
            ("surprise", surprise),
            ("speech_ah", speech_ah),
        ] {
            let rgba = render_library_face(&gpu, id, &weights, &id.complexion(), 512, 512)
                .expect("render expression proof succeeds");
            let img = image::RgbaImage::from_raw(512, 512, rgba)
                .expect("valid 512x512 RGBA expression proof buffer");
            let path = out_dir.join(format!("ellis_{label}.png"));
            img.save(&path).expect("save expression proof PNG");
            println!("Saved {}", path.display());
        }
    }

    #[test]
    fn capture_portraits_when_env_set() {
        let Some(out_dir) = std::env::var_os("FP_AMOK_PORTRAIT_OUT") else {
            return;
        };
        let out_dir = std::path::PathBuf::from(out_dir);
        std::fs::create_dir_all(&out_dir).expect("create portrait output directory");
        let prefix =
            std::env::var("FP_AMOK_PORTRAIT_PREFIX").unwrap_or_else(|_| "before".to_string());
        let gpu = WgpuRenderDevice::new_or_fallback();
        assert!(
            gpu.device().is_some() || !cfg!(target_os = "macos"),
            "macOS Metal device must be available for portrait capture"
        );
        if gpu.device().is_none() {
            return;
        }
        let pose = PersonaFacePose::Neutral;
        let weights = pose.weights();
        for id in PersonaFaceId::ALL {
            let rgba = render_library_face(&gpu, id, &weights, &id.complexion(), 512, 512)
                .expect("render_library_face succeeds");
            let img = image::RgbaImage::from_raw(512, 512, rgba)
                .expect("valid 512x512 RGBA portrait buffer");
            let path = out_dir.join(format!("{prefix}_{}.png", id.name().to_lowercase()));
            img.save(&path).expect("save portrait PNG");
            println!("Saved {}", path.display());
        }
        if prefix == "after" {
            let rgba = render_library_face_with_lookdev(
                &gpu,
                PersonaFaceId::Ellis,
                &weights,
                &PersonaFaceId::Ellis.complexion(),
                512,
                512,
                PortraitLookdevPreset::RembrandtWarm,
            )
            .expect("render_library_face_with_lookdev succeeds");
            let img = image::RgbaImage::from_raw(512, 512, rgba)
                .expect("valid 512x512 RGBA portrait buffer");
            let path = out_dir.join("after_ellis_rembrandt.png");
            img.save(&path).expect("save rembrandt portrait PNG");
            println!("Saved {}", path.display());
        }
    }
}
