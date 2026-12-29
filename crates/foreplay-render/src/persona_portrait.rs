//! Shared Persona library portrait pipeline for Studio and offline captures.

use bevy_math::{Vec2, Vec3};
use foreplay_core::metahuman_contextual::FacsControl;
use foreplay_eyes::{Eye, EyeAnatomy, EyeSurface, IrisRecipe, Pigment, ScleraRecipe, UvLayout};
use foreplay_persona::{
    HairStrand, HairVolumeVoxelGrid, PersonaLodTier, RAW_EXPRESSION_COUNT, SkinComplexionParams,
    SkinOpticsVertex,
    face_library::{PersonaFaceId, PersonaFaceMesh, mesh_normals},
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
const TEETH_WIDTH: u32 = 256;
const TEETH_HEIGHT: u32 = 64;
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

struct TeethMaterial {
    albedo: Vec<u8>,
    srmf: Vec<u8>,
}

fn teeth_material() -> &'static TeethMaterial {
    static TEETH: std::sync::OnceLock<TeethMaterial> = std::sync::OnceLock::new();
    TEETH.get_or_init(teeth_texture)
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
    let face_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &face.positions,
            normals: &face.normals,
            uvs: face.uvs,
            indices: face.indices,
            albedo_rgba: Some((&material.albedo, MAP_SIZE, MAP_SIZE)),
            normal_rgba: Some((&material.pores.normal_rgba, MAP_SIZE, MAP_SIZE)),
            srmf_rgba: Some((&material.pores.srmf_rgba, MAP_SIZE, MAP_SIZE)),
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
    let teeth = dental_arch(
        &face.positions,
        weights[FacsControl::JawOpen.index()].clamp(0.0, 1.0),
    );
    let teeth_tex = teeth_material();
    submeshes.push(teeth.submesh(
        Some((&teeth_tex.albedo, TEETH_WIDTH, TEETH_HEIGHT)),
        Some((&teeth_tex.srmf, TEETH_WIDTH, TEETH_HEIGHT)),
    ));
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
    let jaw = weights[FacsControl::JawOpen.index()].clamp(0.0, 1.0);
    let teeth = dental_arch(&face.positions, jaw);
    let mut positions = face.positions;
    let mut indices = face.indices.to_vec();
    for part in eyes().into_iter().chain(std::iter::once(teeth)) {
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

fn dental_arch(positions: &[Vec3], open: f32) -> Surface {
    static ANCHORS: std::sync::OnceLock<[usize; 16]> = std::sync::OnceLock::new();
    let anchors = ANCHORS.get_or_init(|| {
        let rest = PersonaFaceMesh::rest_positions();
        std::array::from_fn(|i| {
            let x = (i as f32 % 8.0 - 3.5) * 0.0051;
            let y = if i < 8 { 1.5593 } else { 1.5532 };
            let cost =
                |p: &Vec3| (p.x - x).powi(2) + (p.y - y).powi(2) + 0.17 * (p.z - 0.144).powi(2);
            rest.iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| cost(a).total_cmp(&cost(b)))
                .expect("cooked face vertices")
                .0
        })
    });
    let mut teeth = Surface::default();
    let opening = smoothstep(0.12, 0.65, open);
    for (i, &index) in anchors.iter().enumerate() {
        let anchor = positions[index];
        let upper = i < 8;
        let y = if upper {
            -0.0032
        } else {
            0.001 + opening * 0.0047
        };
        let depth = if upper {
            0.0065 + (1.0 - smoothstep(0.0, 0.15, open)) * 0.004
        } else {
            0.011 - opening * 0.006
        };
        let mut part = ellipsoid(
            anchor + Vec3::new(0.0, y, -depth),
            Vec3::new(0.0030, if upper { 0.0043 } else { 0.0030 }, 0.0024),
            12,
            0.57,
        );
        // Map each tooth across one column of the 256×64 arch atlas with v=0 at the gumline
        // and v=1 at the incisal cutting edge so crevice AO and gingiva align per tooth.
        let col = (i % 8) as f32;
        for uv in &mut part.uv {
            let local_u = uv.x.clamp(0.0, 1.0);
            let local_v = if upper {
                uv.y.clamp(0.0, 1.0)
            } else {
                (1.0 - uv.y).clamp(0.0, 1.0)
            };
            *uv = Vec2::new((col + local_u) / 8.0, local_v);
        }
        let offset = teeth.vertices.len() as u32;
        teeth.vertices.extend(part.vertices);
        teeth.normals.extend(part.normals);
        teeth.uv.extend(part.uv);
        teeth
            .indices
            .extend(part.indices.into_iter().map(|index| index + offset));
    }
    teeth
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

fn teeth_texture() -> TeethMaterial {
    let mut albedo = Vec::with_capacity((TEETH_WIDTH * TEETH_HEIGHT * 4) as usize);
    let mut srmf = Vec::with_capacity((TEETH_WIDTH * TEETH_HEIGHT * 4) as usize);
    for j in 0..TEETH_HEIGHT {
        let v = (j as f32 + 0.5) / TEETH_HEIGHT as f32;
        for i in 0..TEETH_WIDTH {
            let u = (i as f32 + 0.5) / TEETH_WIDTH as f32;
            let arch_u = u * 8.0;
            let tooth_idx = arch_u.floor().clamp(0.0, 7.0);
            let tooth_u = arch_u.fract();
            // Lateral arch darkening (central incisors brighter, premolars recessed).
            let arch_shade = 1.0 - 0.14 * ((tooth_idx - 3.5).abs() / 3.5).powf(1.6);
            // Inter-tooth embrasure crevice AO at the mesial/distal borders.
            let edge_dist = tooth_u.min(1.0 - tooth_u);
            let crevice_ao = smoothstep(0.0, 0.18, edge_dist);
            let gum_scallop = 0.16 + 0.07 * (1.0 - (2.0 * tooth_u - 1.0).powi(2));
            let is_gum = 1.0 - smoothstep(gum_scallop - 0.035, gum_scallop + 0.04, v);
            let cervical = 1.0 - smoothstep(gum_scallop, gum_scallop + 0.24, v);
            let incisal = smoothstep(0.76, 1.0, v);
            let perikymata = (noise(tooth_u * 14.0 + tooth_idx * 5.0, v * 28.0, 913) - 0.5) * 6.0;
            let gum_capillary = noise(u * 42.0, v * 16.0, 977);
            // Base enamel ivory warming at the cervix and subtly cooling/translucent at the edge.
            let mut r = 216.0 - 10.0 * cervical - 16.0 * incisal + perikymata;
            let mut g = 205.0 - 20.0 * cervical - 12.0 * incisal + perikymata * 0.9;
            let mut b = 183.0 - 30.0 * cervical - 2.0 * incisal + perikymata * 0.8;
            let enamel_ao = (0.48 + 0.52 * crevice_ao) * arch_shade;
            r *= enamel_ao;
            g *= enamel_ao;
            b *= enamel_ao;
            // Wet pink gingival gumline blend.
            let gum_r = (168.0 + 20.0 * gum_capillary) * (0.72 + 0.28 * crevice_ao) * arch_shade;
            let gum_g = (90.0 + 10.0 * gum_capillary) * (0.68 + 0.32 * crevice_ao) * arch_shade;
            let gum_b = (92.0 + 8.0 * gum_capillary) * (0.68 + 0.32 * crevice_ao) * arch_shade;
            r = r + (gum_r - r) * is_gum;
            g = g + (gum_g - g) * is_gum;
            b = b + (gum_b - b) * is_gum;
            albedo.extend([
                r.clamp(0.0, 255.0).round() as u8,
                g.clamp(0.0, 255.0).round() as u8,
                b.clamp(0.0, 255.0).round() as u8,
                255,
            ]);
            // Glossy wet saliva film over enamel and slightly softer wet gingiva with crevice AO.
            let spec = (176.0 - 22.0 * is_gum) * (0.65 + 0.35 * crevice_ao);
            let rough = 42.0 + 36.0 * is_gum + 28.0 * (1.0 - crevice_ao);
            let ao = (0.42 + 0.58 * crevice_ao) * (1.0 - 0.14 * is_gum) * 255.0;
            let flush = 28.0 + 160.0 * is_gum;
            srmf.extend([
                spec.clamp(0.0, 255.0).round() as u8,
                rough.clamp(0.0, 255.0).round() as u8,
                ao.clamp(0.0, 255.0).round() as u8,
                flush.clamp(0.0, 255.0).round() as u8,
            ]);
        }
    }
    TeethMaterial { albedo, srmf }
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
    fn portrait_textures_and_teeth_have_expected_resolutions_and_ranges() {
        let teeth = teeth_material();
        assert_eq!(teeth.albedo.len(), (TEETH_WIDTH * TEETH_HEIGHT * 4) as usize);
        assert_eq!(teeth.srmf.len(), (TEETH_WIDTH * TEETH_HEIGHT * 4) as usize);
        // Top row (gumline) must be noticeably redder than mid-tooth enamel.
        let px = |row: u32, col: u32| -> &[u8] {
            let i = ((row * TEETH_WIDTH + col) * 4) as usize;
            &teeth.albedo[i..i + 4]
        };
        let gum = px(2, 16);
        let enamel = px(32, 16);
        assert!(
            i32::from(gum[0]) - i32::from(gum[1]) > i32::from(enamel[0]) - i32::from(enamel[1]) + 25,
            "gumline {gum:?} must be pinker than enamel {enamel:?}"
        );
        // Inter-tooth border must carry darker crevice AO than tooth center.
        let border_ao = teeth.srmf[((32 * TEETH_WIDTH) * 4 + 2) as usize];
        let center_ao = teeth.srmf[((32 * TEETH_WIDTH + 16) * 4 + 2) as usize];
        assert!(border_ao < center_ao, "border AO {border_ao} < center AO {center_ao}");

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

        let face = PersonaFaceMesh::evaluate(PersonaFaceId::Ellis, &PersonaFacePose::Neutral.weights());
        let strands = groom(&face, &look);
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
