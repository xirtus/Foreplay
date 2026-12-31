//! Render headless offscreen PNG snapshots of the Persona Studio UI and real 3D head portrait.
//!
//! Usage:
//! `cargo run -p foreplay-editor --example snapshot_persona`

use std::{
    collections::HashMap,
    error::Error,
    path::{Path, PathBuf},
};

use bevy_math::{Mat3, Mat4, Vec2, Vec3};
use eframe::{egui_wgpu, wgpu};
use egui::{Color32, CornerRadius, Margin, RichText, Stroke};
use foreplay_assets::glb::load_glb_or_gltf_bytes;
use foreplay_core::metahuman_contextual::FacsControl;
use foreplay_editor::{
    persona_studio::{FaceBoardPreset, PersonaStudioPanel, PersonaStudioTab},
    theme::{
        CHROMA_CYAN_2D, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, STUDIO_OBSIDIAN_BORDER,
        STUDIO_OBSIDIAN_CANVAS, STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_PANEL,
        STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL, apply_studio_obsidian_theme,
    },
};
use foreplay_persona::{
    AnatomicalBodySegmentDeformer, AnatomicalPhenotypeParams, BodyMeasurements, FueShinglingPlant,
    GroomModifierKind, GroomNodeGraph, HairCardAtlas, HairCardTextureAtlas, HairCurveXpbdAttrs,
    HairGuideTube, HairLockCluster, HairStrand, HairVolumeVoxelGrid, MaleSkinSynthesisParams,
    MaleTextureUvRegions, PersonaBodyPreset, PersonaLodTier, PersonaSkinTextureGenerator,
    PersonaToolCommand, PhysiologicalSkinState, RAW_EXPRESSION_COUNT, SkinComplexionParams,
    SomaUnifiedBodyAdapter, StrandToCardBaker, apply_facs_expressions_procedural,
    densify_hero_strands, pack_skin_optics_vertices,
};
use foreplay_render::{
    HairXpbdSimUniformsGpu, PersonaCharacterSubmesh, PersonaGpuFrameDispatch,
    PersonaHairGpuPipeline, PersonaLineupEntry, PersonaMeshInput, WgpuRenderDevice,
};

const OUT_DIR: &str =
    "/Users/xmacbookm5/.gemini/antigravity/brain/75512104-4d62-4cf2-a73b-2921c5170c7c";
const UI_WIDTH: u32 = 1280;
const UI_HEIGHT: u32 = 720;
const PORTRAIT_SIZE: u32 = 768;
const FULLBODY_WIDTH: u32 = 768;
const FULLBODY_HEIGHT: u32 = 1024;
const LINEUP_WIDTH: u32 = 1920;
const LINEUP_HEIGHT: u32 = 1024;
const ELIZA_BASE_HEIGHT_M: f32 = 1.7261;
const ELIZA_BASE_FOOT_Y: f32 = -0.0054;
const ELIZA_REST_ARM_ABDUCTION_DEG: f32 = 35.5;
const ELIZA_LINEUP_ARM_ABDUCTION_DEG: f32 = 82.0;
const HEAD_SRMF_IMG_IDX: usize = 10_000;
const BODY_SRMF_IMG_IDX: usize = 10_001;

struct LoadedHeadMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

struct OwnedImageRgba {
    bytes: Vec<u8>,
    width: u32,
    height: u32,
}

#[derive(Clone)]
struct OwnedCharacterSubmesh {
    name: String,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
    albedo_image_idx: Option<usize>,
    normal_image_idx: Option<usize>,
    srmf_image_idx: Option<usize>,
    raw_base_color_factor: [f32; 4],
    base_color_tint: [f32; 4],
    alpha_cutoff: f32,
    is_hair_or_eyelash: bool,
    is_eye: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ElizaHairStyle {
    AuburnWaves,
    BlondeBob,
    BlackCurls,
    MaleSilverDark,
    MaleEspresso,
    MaleWarmBrown,
}

#[derive(Clone, Copy, Debug)]
struct HairStylePalette {
    base_color: [f32; 3],
    melanin: f32,
    redness: f32,
    brow_tint_scale: [f32; 3],
}

impl ElizaHairStyle {
    fn palette(self) -> HairStylePalette {
        match self {
            Self::AuburnWaves => HairStylePalette {
                base_color: [0.72, 0.30, 0.14],
                melanin: 0.24,
                redness: 0.90,
                brow_tint_scale: [0.24, 0.095, 0.048],
            },
            Self::BlondeBob => HairStylePalette {
                base_color: [0.95, 0.88, 0.66],
                melanin: 0.07,
                redness: 0.16,
                brow_tint_scale: [0.36, 0.30, 0.20],
            },
            Self::BlackCurls => HairStylePalette {
                base_color: [0.05, 0.045, 0.045],
                melanin: 0.95,
                redness: 0.05,
                brow_tint_scale: [0.045, 0.038, 0.038],
            },
            Self::MaleSilverDark => HairStylePalette {
                // Cool slate-silver compensated for eumelanin blue absorption so it reads silver-dark,
                // not olive-brown.
                base_color: [0.58, 0.62, 0.68],
                melanin: 0.28,
                redness: 0.02,
                brow_tint_scale: [0.16, 0.16, 0.17],
            },
            Self::MaleEspresso => HairStylePalette {
                base_color: [0.14, 0.09, 0.065],
                melanin: 0.80,
                redness: 0.14,
                brow_tint_scale: [0.09, 0.06, 0.045],
            },
            Self::MaleWarmBrown => HairStylePalette {
                base_color: [0.30, 0.19, 0.11],
                melanin: 0.58,
                redness: 0.26,
                brow_tint_scale: [0.16, 0.10, 0.065],
            },
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::AuburnWaves => "auburn_waves",
            Self::BlondeBob => "blonde_bob",
            Self::BlackCurls => "black_curls",
            Self::MaleSilverDark => "male_silver_dark",
            Self::MaleEspresso => "male_espresso",
            Self::MaleWarmBrown => "male_warm_brown",
        }
    }

    fn is_male_cut(self) -> bool {
        matches!(
            self,
            Self::MaleSilverDark | Self::MaleEspresso | Self::MaleWarmBrown
        )
    }
}

struct LineupBodySpec {
    preset: PersonaBodyPreset,
    solo_filename: Option<&'static str>,
    x_offset: f32,
    skin_base: SkinComplexionParams,
    hair_style: ElizaHairStyle,
}

struct LoadedCharacterGlb {
    submeshes: Vec<OwnedCharacterSubmesh>,
    images: HashMap<usize, OwnedImageRgba>,
}

struct PortraitStats {
    caption: String,
    render_size: (u32, u32),
    submesh_count: usize,
    vertex_count: usize,
    triangle_count: usize,
    skin_optics_bytes: usize,
    albedo_size: (u32, u32),
    normal_size: (u32, u32),
    gpu_passes: u32,
}

fn main() -> Result<(), Box<dyn Error>> {
    let out_dir = Path::new(OUT_DIR);
    std::fs::create_dir_all(out_dir)?;

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let eliza_glb_path = repo_root.join("port_mounts/oracle-runs/ElizaCassan_study.glb");

    let gpu = WgpuRenderDevice::new_or_fallback();
    let tex_atlas = HairCardTextureAtlas::bake_procedural_strand_atlas(1024, 1024, 4, 4);
    println!(
        "Baked HairCardTextureAtlas ({}x{}, 4x4 grid, {} bytes RGBA8)",
        tex_atlas.width,
        tex_atlas.height,
        tex_atlas.rgba_data.len()
    );

    // 1. Build shared physiology base + render 3 distinct character diversity proofs.
    let phys_state = PhysiologicalSkinState {
        heart_rate_bpm: 74.0,
        blush_intensity: 0.22,
        pupil_dilation: 0.38,
        ..Default::default()
    };
    let time_s = 0.35_f32;

    let auburn_base_skin = SkinComplexionParams {
        melanin: 0.16,
        hemoglobin_flush: 0.34,
        scatter_radius_mm: 1.5,
        pore_scale: 1.0,
        oil_sheen: 0.12,
        sweat_amount: 0.02,
        freckle_density: 0.45,
        ..Default::default()
    };
    let auburn_skin = phys_state.modulate_complexion(&auburn_base_skin, time_s);

    let (portrait_rgba, groomed_strands, hair_atlas, stats) = if eliza_glb_path.exists() {
        let mut character = load_character_glb(&eliza_glb_path)?;
        bind_eliza_srmf_textures(&repo_root, &mut character)?;
        let base_head_sub = character
            .submeshes
            .iter()
            .find(|s| {
                let n = s.name.to_ascii_lowercase();
                n.contains("head") && !n.contains("headgear")
            })
            .ok_or("ElizaCassan_study.glb missing head submesh for scalp hair growth")?;
        let base_portrait_subs: Vec<OwnedCharacterSubmesh> = character
            .submeshes
            .iter()
            .filter(|s| !s.name.to_ascii_lowercase().contains("body"))
            .cloned()
            .collect();

        // --- 1. Three distinct fitting female haircut & color close-up portraits (768x768) ---
        let deep_melanin_base_skin = SkinComplexionParams {
            melanin: 0.78,
            hemoglobin_flush: 0.28,
            scatter_radius_mm: 1.25,
            pore_scale: 1.08,
            oil_sheen: 0.18,
            sweat_amount: 0.03,
            freckle_density: 0.04,
            ..Default::default()
        };
        let deep_melanin_skin = phys_state.modulate_complexion(&deep_melanin_base_skin, time_s);

        let haircut_specs = [
            (
                ElizaHairStyle::AuburnWaves,
                "persona_haircut_1_auburn_waves.png",
                auburn_skin,
                build_facs_expression_weights(FaceBoardPreset::Smile, 1.0),
                "Smile",
            ),
            (
                ElizaHairStyle::BlondeBob,
                "persona_haircut_2_blonde_bob.png",
                auburn_skin,
                build_facs_expression_weights(FaceBoardPreset::Smile, 0.85),
                "Smile(0.85)",
            ),
            (
                ElizaHairStyle::BlackCurls,
                "persona_haircut_3_black_curls.png",
                deep_melanin_skin,
                build_subtle_facs_expression(0.32, 0.14),
                "SubtleSmile",
            ),
        ];

        let mut cut1_out: Option<(Vec<u8>, Vec<HairStrand>, HairCardAtlas)> = None;
        for (style, filename, skin_params, facs_weights, expr_label) in haircut_specs {
            let pal = style.palette();
            let (strands, _raw_atlas, voxel_grid, tel) = build_eliza_scalp_hair_and_bake(
                &gpu,
                &base_head_sub.positions,
                &base_head_sub.normals,
                &base_head_sub.indices,
                style,
            )?;
            let atlas = bake_strands_to_atlas(&strands, style);
            println!(
                "Haircut {} (expr={expr_label}): guide_tubes={} -> hero_3d_strands={} (voxel={:?}) -> xpbd_steps={} (max_disp={:.4}m) -> fallback_cards={}q",
                style.label(),
                tel.tube_count,
                strands.len(),
                voxel_grid.dims,
                tel.xpbd_steps,
                tel.max_xpbd_displacement_m,
                atlas.quads.len(),
            );
            let mut portrait_subs = base_portrait_subs.clone();
            apply_head_facs_expression(&mut portrait_subs, &facs_weights);
            let portrait_refs: Vec<&OwnedCharacterSubmesh> = portrait_subs.iter().collect();
            let (radii, thicknesses) = build_fullbody_skin_optics_refs(&portrait_refs);
            let skin_verts = pack_skin_optics_vertices(&radii, &thicknesses);
            // HeroLod0 close-up portraits use true 3D Catmull-Rom cylindrical hair strands +
            // HairVolumeVoxelGrid deep self-shadowing (`hair_cards` intentionally empty).
            let dispatch = PersonaGpuFrameDispatch::from_persona(
                &skin_params,
                PersonaLodTier::HeroLod0,
                &skin_verts,
                &[],
            )
            .with_hero_strands(strands.clone(), Some(voxel_grid))
            .with_hair_atlas_grid(atlas.atlas_cols, atlas.atlas_rows)
            .with_hair_texture_atlas(
                tex_atlas.rgba_data.clone(),
                tex_atlas.width,
                tex_atlas.height,
            )
            .with_hair_appearance(pal.base_color, pal.melanin, pal.redness);
            let gpu_subs =
                make_gpu_submeshes(&portrait_refs, &character.images, None, pal.brow_tint_scale);
            let rgba = gpu.render_persona_character_offscreen_rgba(
                &dispatch,
                &gpu_subs,
                PORTRAIT_SIZE,
                PORTRAIT_SIZE,
            )?;
            let path = out_dir.join(filename);
            image::save_buffer(
                &path,
                &rgba,
                PORTRAIT_SIZE,
                PORTRAIT_SIZE,
                image::ColorType::Rgba8,
            )?;
            println!(
                "Saved {} ({}x{}, {} submeshes, {} hero 3D strands, {} bytes on disk)",
                path.display(),
                PORTRAIT_SIZE,
                PORTRAIT_SIZE,
                gpu_subs.len(),
                strands.len(),
                std::fs::metadata(&path)?.len()
            );
            if style == ElizaHairStyle::AuburnWaves {
                cut1_out = Some((rgba, strands, atlas));
            }
        }
        let (portrait_rgba_1, groomed_strands_1, hair_atlas_1) =
            cut1_out.ok_or("missing Cut 1 Auburn Waves portrait")?;

        // --- 2. All 6 PersonaBodyPreset full-bodied characters driven by AnatomicalBodySegmentDeformer ---
        struct LineupCharacterOwned {
            label: &'static str,
            preset_name: &'static str,
            submeshes: Vec<OwnedCharacterSubmesh>,
            image_overrides: HashMap<usize, OwnedImageRgba>,
            skin_verts: Vec<foreplay_persona::SkinOpticsVertex>,
            dispatch: PersonaGpuFrameDispatch,
            brow_tint: [f32; 3],
            height_m: f32,
            weight_kg: f32,
        }

        let warm_tan_skin = SkinComplexionParams {
            melanin: 0.42,
            hemoglobin_flush: 0.28,
            scatter_radius_mm: 1.38,
            pore_scale: 1.05,
            oil_sheen: 0.14,
            sweat_amount: 0.02,
            freckle_density: 0.16,
            ..Default::default()
        };
        let olive_male_base_skin = SkinComplexionParams {
            melanin: 0.34,
            hemoglobin_flush: 0.24,
            scatter_radius_mm: 1.30,
            pore_scale: 1.30,
            oil_sheen: 0.14,
            sweat_amount: 0.02,
            freckle_density: 0.08,
            ..Default::default()
        };
        let bronzed_male_skin = SkinComplexionParams {
            melanin: 0.54,
            hemoglobin_flush: 0.26,
            scatter_radius_mm: 1.28,
            pore_scale: 1.28,
            oil_sheen: 0.16,
            sweat_amount: 0.02,
            freckle_density: 0.06,
            ..Default::default()
        };

        let (relaxed_subs, deformer) =
            prepare_eliza_relaxed_rest_and_deformer(&character.submeshes);
        let lineup_xs = [-1.75_f32, -1.05, -0.35, 0.35, 1.05, 1.75];
        let body_configs = [
            LineupBodySpec {
                preset: PersonaBodyPreset::FemalePetiteSlender,
                solo_filename: Some("persona_fullbody_1.png"),
                x_offset: lineup_xs[0],
                skin_base: auburn_base_skin,
                hair_style: ElizaHairStyle::BlondeBob,
            },
            LineupBodySpec {
                preset: PersonaBodyPreset::FemaleAthleticToned,
                solo_filename: None,
                x_offset: lineup_xs[1],
                skin_base: warm_tan_skin,
                hair_style: ElizaHairStyle::AuburnWaves,
            },
            LineupBodySpec {
                preset: PersonaBodyPreset::FemaleCurvyHeavy,
                solo_filename: Some("persona_fullbody_2.png"),
                x_offset: lineup_xs[2],
                skin_base: deep_melanin_base_skin,
                hair_style: ElizaHairStyle::BlackCurls,
            },
            LineupBodySpec {
                preset: PersonaBodyPreset::MaleLeanSlender,
                solo_filename: None,
                x_offset: lineup_xs[3],
                skin_base: auburn_base_skin,
                hair_style: ElizaHairStyle::MaleEspresso,
            },
            LineupBodySpec {
                preset: PersonaBodyPreset::MaleAthleticMuscular,
                solo_filename: Some("persona_fullbody_3_male.png"),
                x_offset: lineup_xs[4],
                skin_base: olive_male_base_skin,
                hair_style: ElizaHairStyle::MaleSilverDark,
            },
            LineupBodySpec {
                preset: PersonaBodyPreset::MaleBroadHeavy,
                solo_filename: None,
                x_offset: lineup_xs[5],
                skin_base: bronzed_male_skin,
                hair_style: ElizaHairStyle::MaleWarmBrown,
            },
        ];

        // Cache canonical grounded-space hair strands per style so each preset deforms them directly.
        let mut canonical_strands_cache: HashMap<
            u8,
            (Vec<HairStrand>, HairVolumeVoxelGrid, PersonaHairTelemetry),
        > = HashMap::new();
        let grounded_head_ref = relaxed_subs
            .iter()
            .find(|s| {
                let n = s.name.to_ascii_lowercase();
                n.contains("head") && !n.contains("headgear")
            })
            .ok_or("Relaxed ElizaCassan character missing head submesh")?;

        let mut lineup_chars: Vec<LineupCharacterOwned> = Vec::with_capacity(body_configs.len());
        let mut ref_total_verts = 0_usize;
        let mut ref_total_tris = 0_usize;
        let mut ref_optics_bytes = 0_usize;

        for cfg in body_configs {
            let pheno = cfg.preset.phenotype();
            let meas = cfg.preset.measurements();
            let weight_kg = cfg.preset.weight_kg();
            let (_body_params, synth_skin) =
                SomaUnifiedBodyAdapter::synthesize_body_and_skin(&pheno, &meas, &cfg.skin_base);
            let skin_final = SkinComplexionParams {
                melanin: cfg.skin_base.melanin,
                freckle_density: cfg.skin_base.freckle_density,
                oil_sheen: cfg.skin_base.oil_sheen,
                pore_scale: cfg.skin_base.pore_scale,
                hemoglobin_flush: cfg
                    .skin_base
                    .hemoglobin_flush
                    .max(synth_skin.hemoglobin_flush * 0.8),
                ..synth_skin
            };

            // Deform every submesh cleanly via AnatomicalBodySegmentDeformer (`deform_indexed_mesh`
            // on body/head skin meshes, `deform_mesh` on eyes/brows/lashes to preserve card normals).
            let mut local_subs: Vec<OwnedCharacterSubmesh> = relaxed_subs
                .iter()
                .map(|sub| {
                    let n_lc = sub.name.to_ascii_lowercase();
                    let is_eye_brow_lash =
                        n_lc.contains("eye") || n_lc.contains("brow") || n_lc.contains("lash");
                    let (positions, normals) = if is_eye_brow_lash {
                        deformer.deform_mesh(&sub.positions, &sub.normals, &pheno, &meas)
                    } else {
                        deformer.deform_indexed_mesh(&sub.positions, &sub.indices, &pheno, &meas)
                    };
                    OwnedCharacterSubmesh {
                        positions,
                        normals,
                        ..sub.clone()
                    }
                })
                .collect();

            // Strictly re-seat lowest foot vertex to y = 0.0 (protects against sub-mm GLB offset drift).
            let min_y_raw = local_subs
                .iter()
                .filter(|s| s.name.to_ascii_lowercase().contains("body"))
                .flat_map(|s| s.positions.iter().map(|p| p.y))
                .fold(0.0_f32, f32::min);
            if min_y_raw.abs() > 1e-5 {
                for sub in &mut local_subs {
                    for p in &mut sub.positions {
                        p.y -= min_y_raw;
                    }
                }
            }

            // Relax arms cleanly from Eliza's true 35.5° A-pose down to 82° AFTER
            // `AnatomicalBodySegmentDeformer` runs so 100% of hand/thumb vertices stay tightly
            // owned by `HandL/R` (zero thumb cross-talk with Thigh/Pelvis!) and all 6 lineup
            // characters have clean lateral gaps between their hands.
            relax_deformed_body_arms(&mut local_subs, &pheno, &meas, min_y_raw);

            // Apply preset-appropriate rigged procedural FACS expression on `head`.
            let lineup_facs = match cfg.preset {
                PersonaBodyPreset::FemalePetiteSlender => {
                    build_facs_expression_weights(FaceBoardPreset::Smile, 0.55)
                }
                PersonaBodyPreset::FemaleAthleticToned => {
                    build_facs_expression_weights(FaceBoardPreset::Smile, 0.50)
                }
                PersonaBodyPreset::FemaleCurvyHeavy => build_subtle_facs_expression(0.30, 0.12),
                PersonaBodyPreset::MaleLeanSlender
                | PersonaBodyPreset::MaleAthleticMuscular
                | PersonaBodyPreset::MaleBroadHeavy => build_subtle_facs_expression(0.18, 0.08),
            };
            apply_head_facs_expression(&mut local_subs, &lineup_facs);

            // For male presets, synthesize male-calibrated head & body albedo + SRMF overrides
            // to remove female makeup/lipstick/chest shading and add stubble + male roughness/cavity.
            let is_male_preset = matches!(
                cfg.preset,
                PersonaBodyPreset::MaleLeanSlender
                    | PersonaBodyPreset::MaleAthleticMuscular
                    | PersonaBodyPreset::MaleBroadHeavy
            );
            let image_overrides = if is_male_preset {
                build_male_texture_overrides(
                    &local_subs,
                    &character.images,
                    &skin_final,
                    &pheno,
                    cfg.x_offset,
                )
            } else {
                HashMap::new()
            };

            let style_key = cfg.hair_style as u8;
            if !canonical_strands_cache.contains_key(&style_key) {
                let (strands, _atlas, voxel_grid, tel) = build_eliza_scalp_hair_and_bake(
                    &gpu,
                    &grounded_head_ref.positions,
                    &grounded_head_ref.normals,
                    &grounded_head_ref.indices,
                    cfg.hair_style,
                )?;
                canonical_strands_cache.insert(style_key, (strands, voxel_grid, tel));
            }
            let (base_strands, _base_voxel_grid, tel) = &canonical_strands_cache[&style_key];
            let deformed_strands =
                deform_hair_strands(base_strands, &deformer, &pheno, &meas, min_y_raw);
            let atlas = bake_strands_to_atlas(&deformed_strands, cfg.hair_style);

            let mut world_subs = local_subs.clone();
            for sub in &mut world_subs {
                for p in &mut sub.positions {
                    p.x += cfg.x_offset;
                }
            }
            let mut world_quads = atlas.quads.clone();
            for q in &mut world_quads {
                for p in &mut q.positions {
                    p.x += cfg.x_offset;
                }
            }

            let pal = cfg.hair_style.palette();
            let sub_refs: Vec<&OwnedCharacterSubmesh> = world_subs.iter().collect();
            let (radii, thicknesses) = build_fullbody_skin_optics_refs(&sub_refs);
            let skin_verts = pack_skin_optics_vertices(&radii, &thicknesses);
            if ref_total_verts == 0 {
                ref_total_verts = sub_refs.iter().map(|s| s.positions.len()).sum();
                ref_total_tris = sub_refs.iter().map(|s| s.indices.len() / 3).sum();
                ref_optics_bytes = skin_verts.len() * 2;
            }

            if let Some(filename) = cfg.solo_filename {
                let solo_dispatch = PersonaGpuFrameDispatch::from_persona(
                    &skin_final,
                    PersonaLodTier::HeroLod0,
                    &skin_verts,
                    &atlas.quads,
                )
                .with_hair_atlas_grid(atlas.atlas_cols, atlas.atlas_rows)
                .with_hair_texture_atlas(
                    tex_atlas.rgba_data.clone(),
                    tex_atlas.width,
                    tex_atlas.height,
                )
                .with_hair_appearance(pal.base_color, pal.melanin, pal.redness);
                let solo_refs: Vec<&OwnedCharacterSubmesh> = local_subs.iter().collect();
                let solo_gpu_subs = make_gpu_submeshes(
                    &solo_refs,
                    &character.images,
                    if image_overrides.is_empty() {
                        None
                    } else {
                        Some(&image_overrides)
                    },
                    pal.brow_tint_scale,
                );
                let solo_rgba = gpu.render_persona_character_offscreen_rgba(
                    &solo_dispatch,
                    &solo_gpu_subs,
                    FULLBODY_WIDTH,
                    FULLBODY_HEIGHT,
                )?;
                let solo_path = out_dir.join(filename);
                image::save_buffer(
                    &solo_path,
                    &solo_rgba,
                    FULLBODY_WIDTH,
                    FULLBODY_HEIGHT,
                    image::ColorType::Rgba8,
                )?;
                println!(
                    "Saved {} ({}x{}, {}, {:.1}cm/{:.0}kg, hair={}: {}t->{}s->{}q, {} bytes)",
                    solo_path.display(),
                    FULLBODY_WIDTH,
                    FULLBODY_HEIGHT,
                    cfg.preset.display_name(),
                    meas.height_cm,
                    weight_kg,
                    cfg.hair_style.label(),
                    tel.tube_count,
                    deformed_strands.len(),
                    atlas.quads.len(),
                    std::fs::metadata(&solo_path)?.len()
                );
            }

            let actual_min_y = world_subs
                .iter()
                .flat_map(|s| s.positions.iter().map(|p| p.y))
                .fold(f32::INFINITY, f32::min);
            let actual_max_y = world_subs
                .iter()
                .flat_map(|s| s.positions.iter().map(|p| p.y))
                .fold(f32::NEG_INFINITY, f32::max);
            println!(
                "Lineup slot x={:+.2}m | {:24} | {:.1}cm / {:3.0}kg | y=[{:.4},{:.4}]m | hair={} ({}t->{}s->{}q)",
                cfg.x_offset,
                cfg.preset.display_name(),
                meas.height_cm,
                weight_kg,
                actual_min_y,
                actual_max_y,
                cfg.hair_style.label(),
                tel.tube_count,
                deformed_strands.len(),
                atlas.quads.len(),
            );

            let lineup_dispatch = PersonaGpuFrameDispatch::from_persona(
                &skin_final,
                PersonaLodTier::HeroLod0,
                &skin_verts,
                &world_quads,
            )
            .with_hair_atlas_grid(atlas.atlas_cols, atlas.atlas_rows)
            .with_hair_texture_atlas(
                tex_atlas.rgba_data.clone(),
                tex_atlas.width,
                tex_atlas.height,
            )
            .with_hair_appearance(pal.base_color, pal.melanin, pal.redness);
            lineup_chars.push(LineupCharacterOwned {
                label: cfg.preset.display_name(),
                preset_name: cfg.preset.display_name(),
                submeshes: world_subs,
                image_overrides,
                skin_verts,
                dispatch: lineup_dispatch,
                brow_tint: pal.brow_tint_scale,
                height_m: actual_max_y,
                weight_kg,
            });
        }

        // Build grounded studio floor plane at `y = 0.0` with soft foot contact shadows + calibrated
        // height guide bars behind all 6 characters at 1.58 / 1.70 / 1.74 / 1.76 / 1.85 / 1.90 m.
        let guide_heights = [1.58_f32, 1.70, 1.74, 1.76, 1.85, 1.90];
        let (floor_sub, floor_img) = build_studio_floor_and_guides(&lineup_xs, &guide_heights);
        let floor_skin = SkinComplexionParams {
            melanin: 0.0,
            hemoglobin_flush: 0.0,
            scatter_radius_mm: 0.05,
            pore_scale: 0.05,
            oil_sheen: 0.0,
            sweat_amount: 0.0,
            freckle_density: 0.0,
            ..Default::default()
        };
        let floor_radii = vec![0.02_f32; floor_sub.positions.len()];
        let floor_thick = vec![0.98_f32; floor_sub.positions.len()];
        let floor_optics = pack_skin_optics_vertices(&floor_radii, &floor_thick);
        let floor_dispatch = PersonaGpuFrameDispatch::from_persona(
            &floor_skin,
            PersonaLodTier::HeroLod0,
            &floor_optics,
            &[],
        )
        .with_hair_texture_atlas(
            tex_atlas.rgba_data.clone(),
            tex_atlas.width,
            tex_atlas.height,
        );
        let floor_gpu_sub = vec![PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &floor_sub.positions,
                normals: &floor_sub.normals,
                uvs: &floor_sub.uvs,
                indices: &floor_sub.indices,
                albedo_rgba: Some((
                    floor_img.bytes.as_slice(),
                    floor_img.width,
                    floor_img.height,
                )),
                normal_rgba: None,
                srmf_rgba: None,
                authored_skin: None,
            },
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }];

        let gpu_sub_vecs: Vec<Vec<PersonaCharacterSubmesh<'_>>> = lineup_chars
            .iter()
            .map(|c| {
                let refs: Vec<&OwnedCharacterSubmesh> = c.submeshes.iter().collect();
                make_gpu_submeshes(
                    &refs,
                    &character.images,
                    if c.image_overrides.is_empty() {
                        None
                    } else {
                        Some(&c.image_overrides)
                    },
                    c.brow_tint,
                )
            })
            .collect();
        let mut lineup_entries: Vec<PersonaLineupEntry<'_>> =
            Vec::with_capacity(lineup_chars.len() + 1);
        lineup_entries.push(PersonaLineupEntry {
            dispatch: &floor_dispatch,
            submeshes: &floor_gpu_sub,
        });
        for (c, subs) in lineup_chars.iter().zip(gpu_sub_vecs.iter()) {
            lineup_entries.push(PersonaLineupEntry {
                dispatch: &c.dispatch,
                submeshes: subs,
            });
        }
        let lineup_rgba =
            gpu.render_persona_lineup_offscreen_rgba(&lineup_entries, LINEUP_WIDTH, LINEUP_HEIGHT)?;
        let lineup_path = out_dir.join("persona_fullbody_lineup.png");
        image::save_buffer(
            &lineup_path,
            &lineup_rgba,
            LINEUP_WIDTH,
            LINEUP_HEIGHT,
            image::ColorType::Rgba8,
        )?;
        println!(
            "Saved {} ({}x{}, {} chars on y=0 floor: {}, {} bytes on disk)",
            lineup_path.display(),
            LINEUP_WIDTH,
            LINEUP_HEIGHT,
            lineup_chars.len(),
            lineup_chars
                .iter()
                .map(|c| format!("{}={:.2}m/{:.0}kg", c.preset_name, c.height_m, c.weight_kg))
                .collect::<Vec<_>>()
                .join(", "),
            std::fs::metadata(&lineup_path)?.len()
        );
        // Touch fields so compiler stays silent on diagnostic metadata.
        let _ = lineup_chars
            .iter()
            .map(|c| (c.label, c.skin_verts.len()))
            .count();

        let max_albedo = character
            .submeshes
            .iter()
            .filter_map(|s| s.albedo_image_idx.and_then(|i| character.images.get(&i)))
            .map(|img| (img.width, img.height))
            .max_by_key(|(w, h)| u64::from(*w) * u64::from(*h))
            .unwrap_or((1, 1));
        let max_normal = character
            .submeshes
            .iter()
            .filter_map(|s| s.normal_image_idx.and_then(|i| character.images.get(&i)))
            .map(|img| (img.width, img.height))
            .max_by_key(|(w, h)| u64::from(*w) * u64::from(*h))
            .unwrap_or((1, 1));

        (
            portrait_rgba_1,
            groomed_strands_1,
            hair_atlas_1,
            PortraitStats {
                caption: "ElizaCassan | Fair Freckled | Auburn Waves Marschner | FTL-XPBD | 74 BPM"
                    .to_string(),
                render_size: (PORTRAIT_SIZE, PORTRAIT_SIZE),
                submesh_count: character.submeshes.len(),
                vertex_count: ref_total_verts,
                triangle_count: ref_total_tris,
                skin_optics_bytes: ref_optics_bytes,
                albedo_size: max_albedo,
                normal_size: max_normal,
                gpu_passes: 6,
            },
        )
    } else {
        let (groomed_strands, hair_atlas) = build_groomed_hair_atlas();
        let asset_dir = repo_root.join("port_mounts/fernbank/persona");
        let glb_path = asset_dir.join("LeePerrySmith.glb");
        let albedo_path = asset_dir.join("Map-COL.jpg");
        let normal_path = asset_dir.join("Normal.jpg");

        let head = load_head_mesh(&glb_path)?;
        let albedo_img = image::open(&albedo_path)?.to_rgba8();
        let normal_img = image::open(&normal_path)?.to_rgba8();

        let (radii, thicknesses) = build_anatomical_skin_optics(&head.positions);
        let skin_verts = pack_skin_optics_vertices(&radii, &thicknesses);
        let dispatch = PersonaGpuFrameDispatch::from_persona(
            &auburn_skin,
            PersonaLodTier::HeroLod0,
            &skin_verts,
            &[],
        )
        .with_hair_texture_atlas(
            tex_atlas.rgba_data.clone(),
            tex_atlas.width,
            tex_atlas.height,
        );

        let mesh_input = PersonaMeshInput {
            positions: &head.positions,
            normals: &head.normals,
            uvs: &head.uvs,
            indices: &head.indices,
            albedo_rgba: Some((albedo_img.as_raw(), albedo_img.width(), albedo_img.height())),
            normal_rgba: Some((normal_img.as_raw(), normal_img.width(), normal_img.height())),
            srmf_rgba: None,
            authored_skin: None,
        };
        let portrait_rgba = gpu.render_persona_mesh_offscreen_rgba(
            &dispatch,
            &mesh_input,
            PORTRAIT_SIZE,
            PORTRAIT_SIZE,
        )?;
        let proof1_path = out_dir.join("persona_proof_1_auburn.png");
        image::save_buffer(
            &proof1_path,
            &portrait_rgba,
            PORTRAIT_SIZE,
            PORTRAIT_SIZE,
            image::ColorType::Rgba8,
        )?;

        (
            portrait_rgba,
            groomed_strands,
            hair_atlas,
            PortraitStats {
                caption: "LeePerrySmith Scan | Fallback Mode | 74 BPM".to_string(),
                render_size: (PORTRAIT_SIZE, PORTRAIT_SIZE),
                submesh_count: 1,
                vertex_count: head.positions.len(),
                triangle_count: head.indices.len() / 3,
                skin_optics_bytes: skin_verts.len() * 2,
                albedo_size: albedo_img.dimensions(),
                normal_size: normal_img.dimensions(),
                gpu_passes: 4,
            },
        )
    };

    // --- Proof 3: Male weathered 58yo character (`LeePerrySmith.glb`) with silver-gray swept hair ---
    render_lee_perry_smith_male_proof(&gpu, &repo_root, out_dir, &tex_atlas)?;

    let mut stats = stats;
    if stats.submesh_count > 1 {
        stats.caption = format!(
            "ElizaCassan | {} sub | {} 3D Strands | SRMF + EyePass | Smile | 74 BPM",
            stats.submesh_count,
            groomed_strands.len(),
        );
    }

    // 2. Render Persona Studio UI snapshot (1280x720) alongside Proof 1 character.
    let device = gpu
        .device()
        .ok_or("No hardware wgpu device available for egui snapshot rendering")?;
    let queue = gpu.queue().ok_or("Missing wgpu queue")?;

    let mut panel = PersonaStudioPanel::new("HeroPersona");
    let _ = panel.dispatch(PersonaToolCommand::SetComplexion {
        melanin: auburn_skin.melanin,
        flush: auburn_skin.hemoglobin_flush,
    });
    let _ = panel.dispatch(PersonaToolCommand::BakeHairCards {
        atlas_cols: hair_atlas.atlas_cols,
        atlas_rows: hair_atlas.atlas_rows,
    });
    panel.select_tab(PersonaStudioTab::Face);
    panel.apply_face_board_preset(FaceBoardPreset::Smile);

    let ui_rgba = render_persona_studio_ui_rgba(
        device,
        queue,
        &mut panel,
        &portrait_rgba,
        &phys_state,
        &auburn_skin,
        groomed_strands.len(),
        &hair_atlas,
        &stats,
        UI_WIDTH,
        UI_HEIGHT,
    )?;

    let ui_path = out_dir.join("persona_studio_ui.png");
    image::save_buffer(
        &ui_path,
        &ui_rgba,
        UI_WIDTH,
        UI_HEIGHT,
        image::ColorType::Rgba8,
    )?;
    println!(
        "Saved {} ({}x{}, {} bytes on disk)",
        ui_path.display(),
        UI_WIDTH,
        UI_HEIGHT,
        std::fs::metadata(&ui_path)?.len()
    );

    Ok(())
}

fn load_character_glb(path: &Path) -> Result<LoadedCharacterGlb, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    // Workspace `gltf` crate compiles with `default-features = false` (no `import_slice`),
    // so parse via `foreplay_assets::parse_gltf_from_slice_checked` following the repo convention.
    let gltf = foreplay_assets::parse_gltf_from_slice_checked(&bytes)?;
    let blob = gltf
        .blob
        .as_deref()
        .ok_or("ElizaCassan_study.glb missing GLB binary chunk")?;
    let buffer_data = |buffer: gltf::Buffer<'_>| match buffer.source() {
        gltf::buffer::Source::Bin => Some(blob),
        gltf::buffer::Source::Uri(_) => None,
    };

    let mut images: HashMap<usize, OwnedImageRgba> = HashMap::new();
    let mut decode_image =
        |tex_info: Option<gltf::Texture<'_>>| -> Result<Option<usize>, Box<dyn Error>> {
            let Some(tex) = tex_info else {
                return Ok(None);
            };
            let src = tex.source();
            let img_idx = src.index();
            if images.contains_key(&img_idx) {
                return Ok(Some(img_idx));
            }
            let gltf::image::Source::View { view, .. } = src.source() else {
                return Ok(None);
            };
            let Some(buf) = buffer_data(view.buffer()) else {
                return Ok(None);
            };
            let start = view.offset();
            let end = start + view.length();
            let raw = buf
                .get(start..end)
                .ok_or_else(|| format!("image[{img_idx}] buffer view out of range"))?;
            let decoded = image::load_from_memory(raw)?.to_rgba8();
            let (width, height) = decoded.dimensions();
            images.insert(
                img_idx,
                OwnedImageRgba {
                    bytes: decoded.into_raw(),
                    width,
                    height,
                },
            );
            Ok(Some(img_idx))
        };

    let mut submeshes = Vec::new();
    let scenes: Vec<gltf::Scene<'_>> = if let Some(default_scene) = gltf.default_scene() {
        vec![default_scene]
    } else {
        gltf.scenes().collect()
    };

    for scene in scenes {
        for root in scene.nodes() {
            collect_character_node(
                &root,
                Mat4::IDENTITY,
                &buffer_data,
                &mut decode_image,
                &mut submeshes,
            )?;
        }
    }

    if submeshes.is_empty() {
        return Err("ElizaCassan_study.glb yielded zero renderable triangle submeshes".into());
    }

    Ok(LoadedCharacterGlb { submeshes, images })
}

fn collect_character_node<'a, F, D>(
    node: &gltf::Node<'a>,
    parent_world: Mat4,
    buffer_data: &F,
    decode_image: &mut D,
    out: &mut Vec<OwnedCharacterSubmesh>,
) -> Result<(), Box<dyn Error>>
where
    F: Fn(gltf::Buffer<'_>) -> Option<&'a [u8]>,
    D: FnMut(Option<gltf::Texture<'_>>) -> Result<Option<usize>, Box<dyn Error>>,
{
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_world * local;
    let normal_mat = Mat3::from_mat4(world).inverse().transpose();
    let node_name = node.name().unwrap_or("node");
    // Omit the raw patchy `Hair` mesh and floating `Headgear` bun accessory from
    // `ElizaCassan_study.glb`; we replace them with scalp-grown Persona hair.
    if node_name.eq_ignore_ascii_case("hair") || node_name.eq_ignore_ascii_case("headgear") {
        return Ok(());
    }

    if let Some(mesh) = node.mesh() {
        for (prim_idx, prim) in mesh.primitives().enumerate() {
            let mode = prim.mode();
            if !matches!(
                mode,
                gltf::mesh::Mode::Triangles
                    | gltf::mesh::Mode::TriangleStrip
                    | gltf::mesh::Mode::TriangleFan
            ) {
                continue;
            }
            let reader = prim.reader(|b| buffer_data(b));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<Vec3> = pos_iter
                .map(|p| world.transform_point3(Vec3::from_array(p)))
                .collect();
            if positions.is_empty() {
                continue;
            }

            let indices: Vec<u32> = match reader.read_indices() {
                Some(raw) => {
                    let list: Vec<u32> = raw.into_u32().collect();
                    expand_to_triangles(mode, &list)
                }
                None => {
                    let list: Vec<u32> = (0..positions.len() as u32).collect();
                    expand_to_triangles(mode, &list)
                }
            };
            if indices.len() < 3 {
                continue;
            }

            let normals: Vec<Vec3> = match reader.read_normals() {
                Some(n_iter) => n_iter
                    .map(|n| (normal_mat * Vec3::from_array(n)).normalize_or(Vec3::Z))
                    .collect(),
                None => compute_smooth_normals(&positions, &indices),
            };

            // glTF uses top-left (0, 0) UV origin matching `image::load_from_memory` top-down rows:
            // do NOT flip V for ElizaCassan_study.glb.
            let uvs: Vec<Vec2> = match reader.read_tex_coords(0) {
                Some(uv_iter) => uv_iter.into_f32().map(Vec2::from_array).collect(),
                None => vec![Vec2::ZERO; positions.len()],
            };

            if normals.len() != positions.len() || uvs.len() != positions.len() {
                continue;
            }

            let mat = prim.material();
            let mat_name = mat.name().unwrap_or("");
            let pbr = mat.pbr_metallic_roughness();
            let albedo_image_idx = decode_image(pbr.base_color_texture().map(|t| t.texture()))?;
            let normal_image_idx = decode_image(mat.normal_texture().map(|t| t.texture()))?;

            let node_lc = node_name.to_ascii_lowercase();
            let mat_lc = mat_name.to_ascii_lowercase();
            let is_hair_or_eyelash = node_lc.contains("hair")
                || node_lc.contains("brow")
                || node_lc.contains("lash")
                || mat_lc.contains("hair");
            let is_eye = !is_hair_or_eyelash && node_lc.contains("eye");

            let factor = pbr.base_color_factor();
            // `BlackColour` stores bright grayscale strands masked by alpha, so tint down to
            // deep espresso/obsidian hair so Kajiya-Kay specular sheen reads naturally.
            let base_color_tint = if is_hair_or_eyelash {
                [
                    factor[0] * 0.055,
                    factor[1] * 0.040,
                    factor[2] * 0.032,
                    factor[3],
                ]
            } else {
                factor
            };
            let alpha_cutoff = if is_hair_or_eyelash {
                0.28
            } else {
                match mat.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => 0.0,
                    gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
                    gltf::material::AlphaMode::Blend => 0.35,
                }
            };

            let sub_name = if prim_idx == 0 {
                node_name.to_string()
            } else {
                format!("{node_name}#{prim_idx}")
            };
            out.push(OwnedCharacterSubmesh {
                name: sub_name,
                positions,
                normals,
                uvs,
                indices,
                albedo_image_idx,
                normal_image_idx,
                srmf_image_idx: None,
                raw_base_color_factor: factor,
                base_color_tint,
                alpha_cutoff,
                is_hair_or_eyelash,
                is_eye,
            });
        }
    }

    for child in node.children() {
        collect_character_node(&child, world, buffer_data, decode_image, out)?;
    }
    Ok(())
}

fn expand_to_triangles(mode: gltf::mesh::Mode, src: &[u32]) -> Vec<u32> {
    match mode {
        gltf::mesh::Mode::Triangles => src[..src.len() - (src.len() % 3)].to_vec(),
        gltf::mesh::Mode::TriangleStrip => {
            let mut out = Vec::with_capacity(src.len().saturating_sub(2) * 3);
            for i in 0..src.len().saturating_sub(2) {
                if i % 2 == 0 {
                    out.extend_from_slice(&[src[i], src[i + 1], src[i + 2]]);
                } else {
                    out.extend_from_slice(&[src[i + 1], src[i], src[i + 2]]);
                }
            }
            out
        }
        gltf::mesh::Mode::TriangleFan => {
            let mut out = Vec::with_capacity(src.len().saturating_sub(2) * 3);
            for i in 1..src.len().saturating_sub(1) {
                out.extend_from_slice(&[src[0], src[i], src[i + 1]]);
            }
            out
        }
        _ => Vec::new(),
    }
}

fn make_gpu_submeshes<'a>(
    sub_refs: &[&'a OwnedCharacterSubmesh],
    images: &'a HashMap<usize, OwnedImageRgba>,
    overrides: Option<&'a HashMap<usize, OwnedImageRgba>>,
    brow_lash_tint_scale: [f32; 3],
) -> Vec<PersonaCharacterSubmesh<'a>> {
    let lookup_img = |idx: usize| -> Option<&'a OwnedImageRgba> {
        overrides
            .and_then(|m| m.get(&idx))
            .or_else(|| images.get(&idx))
    };
    sub_refs
        .iter()
        .map(|sub| {
            let albedo_rgba = sub
                .albedo_image_idx
                .and_then(lookup_img)
                .map(|img| (img.bytes.as_slice(), img.width, img.height));
            let normal_rgba = sub
                .normal_image_idx
                .and_then(|i| images.get(&i))
                .map(|img| (img.bytes.as_slice(), img.width, img.height));
            let srmf_rgba = sub
                .srmf_image_idx
                .and_then(lookup_img)
                .map(|img| (img.bytes.as_slice(), img.width, img.height));
            let base_color_tint = if sub.is_hair_or_eyelash {
                [
                    sub.raw_base_color_factor[0] * brow_lash_tint_scale[0],
                    sub.raw_base_color_factor[1] * brow_lash_tint_scale[1],
                    sub.raw_base_color_factor[2] * brow_lash_tint_scale[2],
                    sub.raw_base_color_factor[3],
                ]
            } else {
                sub.base_color_tint
            };
            PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &sub.positions,
                    normals: &sub.normals,
                    uvs: &sub.uvs,
                    indices: &sub.indices,
                    albedo_rgba,
                    normal_rgba,
                    srmf_rgba,
                    authored_skin: None,
                },
                base_color_tint,
                alpha_cutoff: sub.alpha_cutoff,
                is_hair_or_eyelash: sub.is_hair_or_eyelash,
                is_eye: sub.is_eye,
            }
        })
        .collect()
}

fn bind_eliza_srmf_textures(
    repo_root: &Path,
    character: &mut LoadedCharacterGlb,
) -> Result<(), Box<dyn Error>> {
    let head_srmf_path = repo_root.join("port_mounts/oracle-runs/Eliza_Head_SRMF.png");
    let body_srmf_path = repo_root.join("port_mounts/oracle-runs/Eliza_Body_SRMF.png");
    if head_srmf_path.exists() {
        let img = image::open(&head_srmf_path)?.to_rgba8();
        let (width, height) = img.dimensions();
        character.images.insert(
            HEAD_SRMF_IMG_IDX,
            OwnedImageRgba {
                bytes: img.into_raw(),
                width,
                height,
            },
        );
        for sub in &mut character.submeshes {
            let n = sub.name.to_ascii_lowercase();
            if n.contains("head") && !n.contains("headgear") {
                sub.srmf_image_idx = Some(HEAD_SRMF_IMG_IDX);
            }
        }
        println!("Bound Eliza_Head_SRMF.png ({width}x{height}) to head submesh");
    }
    if body_srmf_path.exists() {
        let img = image::open(&body_srmf_path)?.to_rgba8();
        let (width, height) = img.dimensions();
        character.images.insert(
            BODY_SRMF_IMG_IDX,
            OwnedImageRgba {
                bytes: img.into_raw(),
                width,
                height,
            },
        );
        for sub in &mut character.submeshes {
            if sub.name.to_ascii_lowercase().contains("body") {
                sub.srmf_image_idx = Some(BODY_SRMF_IMG_IDX);
            }
        }
        println!("Bound Eliza_Body_SRMF.png ({width}x{height}) to body submesh");
    }
    Ok(())
}

fn build_facs_expression_weights(
    preset: FaceBoardPreset,
    scale: f32,
) -> [f32; RAW_EXPRESSION_COUNT] {
    let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
    for &(ctrl, w) in preset.channels() {
        raw[ctrl.index()] = (w * scale).clamp(0.0, 1.0);
    }
    raw
}

fn build_subtle_facs_expression(smile: f32, cheek_squint: f32) -> [f32; RAW_EXPRESSION_COUNT] {
    let mut raw = [0.0_f32; RAW_EXPRESSION_COUNT];
    raw[FacsControl::MouthSmileLeft.index()] = smile.clamp(0.0, 1.0);
    raw[FacsControl::MouthSmileRight.index()] = smile.clamp(0.0, 1.0);
    raw[FacsControl::CheekSquintLeft.index()] = cheek_squint.clamp(0.0, 1.0);
    raw[FacsControl::CheekSquintRight.index()] = cheek_squint.clamp(0.0, 1.0);
    raw
}

fn apply_head_facs_expression(
    submeshes: &mut [OwnedCharacterSubmesh],
    raw_expressions: &[f32; RAW_EXPRESSION_COUNT],
) {
    for sub in submeshes.iter_mut() {
        let n = sub.name.to_ascii_lowercase();
        if n.contains("head") && !n.contains("headgear") {
            let rest = sub.positions.clone();
            apply_facs_expressions_procedural(raw_expressions, &rest, &mut sub.positions);
            sub.normals = compute_smooth_normals(&sub.positions, &sub.indices);
        }
    }
}

fn blend_male_srmf(male_srmf: &mut [u8], base_srmf: &[u8]) {
    if male_srmf.len() != base_srmf.len() {
        return;
    }
    for (dst, src) in male_srmf.chunks_exact_mut(4).zip(base_srmf.chunks_exact(4)) {
        // Keep male specular/roughness/flush control while preserving fine scanned pore cavity.
        dst[0] = ((dst[0] as f32) * 0.78 + (src[0] as f32) * 0.22)
            .round()
            .clamp(0.0, 255.0) as u8;
        dst[1] = ((dst[1] as f32) * 0.72 + (src[1] as f32) * 0.28)
            .round()
            .clamp(0.0, 255.0) as u8;
        dst[2] = ((dst[2] as f32) * 0.62 + (src[2] as f32) * 0.38)
            .round()
            .clamp(0.0, 255.0) as u8;
        // Flush strictly follows male override so female blush/nipple flush is fully cleared.
    }
}

fn build_male_texture_overrides(
    submeshes: &[OwnedCharacterSubmesh],
    images: &HashMap<usize, OwnedImageRgba>,
    skin: &SkinComplexionParams,
    pheno: &AnatomicalPhenotypeParams,
    x_offset: f32,
) -> HashMap<usize, OwnedImageRgba> {
    let mut overrides = HashMap::new();
    let seed_salt = ((x_offset * 100.0).round() as i32 as u64).wrapping_mul(0x9E37_79B9);
    let base_params = MaleSkinSynthesisParams::from_complexion_and_phenotype(
        skin,
        pheno.sex_spectrum.max(0.92),
        pheno.age_years,
    );

    // UV regions measured directly from `ElizaCassan_head_lod0_mesh` (top-down UV origin).
    let head_regions = MaleTextureUvRegions {
        stubble_uv: [0.25, 0.56, 0.75, 0.77],
        mustache_uv: [0.40, 0.525, 0.60, 0.568],
        brow_left_uv: [0.31, 0.33, 0.45, 0.39],
        brow_right_uv: [0.55, 0.33, 0.69, 0.39],
        lip_uv: [0.405, 0.558, 0.595, 0.640],
        t_zone_uv: [0.36, 0.18, 0.64, 0.54],
        chest_uv: None,
    };
    // Body UVs in `ElizaCassan_body_lod0_mesh` wrap from UDIM `u ∈ [1.01, 1.99]` into `[0.01, 0.99]`;
    // anterior chest lies in `u ∈ [0.379, 0.621], v ∈ [0.123, 0.285]`.
    let body_regions = MaleTextureUvRegions {
        stubble_uv: [0.0, 0.0, 0.0, 0.0],
        mustache_uv: [0.0, 0.0, 0.0, 0.0],
        brow_left_uv: [0.0, 0.0, 0.0, 0.0],
        brow_right_uv: [0.0, 0.0, 0.0, 0.0],
        lip_uv: [0.0, 0.0, 0.0, 0.0],
        t_zone_uv: [0.35, 0.08, 0.65, 0.42],
        chest_uv: Some([0.32, 0.10, 0.68, 0.31]),
    };

    for sub in submeshes {
        let n = sub.name.to_ascii_lowercase();
        let is_head = n.contains("head") && !n.contains("headgear");
        let is_body = n.contains("body");
        if !is_head && !is_body {
            continue;
        }
        let Some(albedo_idx) = sub.albedo_image_idx else {
            continue;
        };
        let Some(src_albedo) = images.get(&albedo_idx) else {
            continue;
        };
        let (params, regions) = if is_head {
            (
                MaleSkinSynthesisParams {
                    stubble_density: base_params.stubble_density.max(0.55),
                    brow_density: base_params.brow_density.max(0.50),
                    makeup_neutralize: 1.0,
                    seed: base_params.seed ^ seed_salt,
                    ..base_params
                },
                head_regions,
            )
        } else {
            (
                MaleSkinSynthesisParams {
                    stubble_density: 0.0,
                    brow_density: 0.0,
                    makeup_neutralize: 1.0,
                    seed: base_params.seed ^ seed_salt ^ 0xB0D1_B0D1,
                    ..base_params
                },
                body_regions,
            )
        };
        let mut ov =
            PersonaSkinTextureGenerator::synthesize_male_albedo_and_srmf_overrides_with_regions(
                Some(&src_albedo.bytes),
                src_albedo.width,
                src_albedo.height,
                &params,
                &regions,
            );
        if is_body {
            // Also flatten residual female areola/nipple contrast and under-bust shading inside
            // the anterior chest UV rect using surrounding torso skin tone so male chests read flat.
            flatten_male_chest_shading(
                &mut ov.albedo_rgba,
                ov.width,
                ov.height,
                [0.36, 0.11, 0.64, 0.30],
            );
        }
        overrides.insert(
            albedo_idx,
            OwnedImageRgba {
                bytes: ov.albedo_rgba,
                width: ov.width,
                height: ov.height,
            },
        );
        if let Some(srmf_idx) = sub.srmf_image_idx {
            if let Some(base_srmf) = images.get(&srmf_idx) {
                if base_srmf.width == ov.width && base_srmf.height == ov.height {
                    blend_male_srmf(&mut ov.srmf_rgba, &base_srmf.bytes);
                }
            }
            overrides.insert(
                srmf_idx,
                OwnedImageRgba {
                    bytes: ov.srmf_rgba,
                    width: ov.width,
                    height: ov.height,
                },
            );
        }
    }
    overrides
}

fn flatten_male_chest_shading(rgba: &mut [u8], width: u32, height: u32, rect: [f32; 4]) {
    if width == 0 || height == 0 || rgba.len() < (width as usize * height as usize * 4) {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let u0 = rect[0];
    let v0 = rect[1];
    let u1 = rect[2];
    let v1 = rect[3];
    // Sample reference torso skin just above the chest rect (clavicle/sternum region).
    let mut sum_r = 0.0_f64;
    let mut sum_g = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut count = 0_u64;
    let ref_y0 = ((v0 - 0.035).max(0.0) * h as f32) as usize;
    let ref_y1 = ((v0 - 0.005).max(0.0) * h as f32).min(h as f32) as usize;
    let ref_x0 = (0.43 * w as f32) as usize;
    let ref_x1 = (0.57 * w as f32).min(w as f32) as usize;
    for y in ref_y0..ref_y1 {
        for x in ref_x0..ref_x1 {
            let off = (y * w + x) * 4;
            sum_r += rgba[off] as f64;
            sum_g += rgba[off + 1] as f64;
            sum_b += rgba[off + 2] as f64;
            count += 1;
        }
    }
    if count == 0 {
        return;
    }
    let ref_rgb = [
        (sum_r / count as f64) as f32,
        (sum_g / count as f64) as f32,
        (sum_b / count as f64) as f32,
    ];
    let cx = 0.5 * (u0 + u1);
    let cy = 0.5 * (v0 + v1);
    let rx = (0.5 * (u1 - u0)).max(1e-4);
    let ry = (0.5 * (v1 - v0)).max(1e-4);
    let y_start = (v0 * h as f32).floor().max(0.0) as usize;
    let y_end = (v1 * h as f32).ceil().min(h as f32) as usize;
    let x_start = (u0 * w as f32).floor().max(0.0) as usize;
    let x_end = (u1 * w as f32).ceil().min(w as f32) as usize;
    for y in y_start..y_end {
        let v = (y as f32 + 0.5) / h as f32;
        for x in x_start..x_end {
            let u = (x as f32 + 0.5) / w as f32;
            let dx = (u - cx) / rx;
            let dy = (v - cy) / ry;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist >= 1.0 {
                continue;
            }
            let mask = 1.0 - smoothstep_f32(0.55, 1.0, dist);
            let off = (y * w + x) * 4;
            let pr = rgba[off] as f32;
            let pg = rgba[off + 1] as f32;
            let pb = rgba[off + 2] as f32;
            let red_excess = (pr - 0.5 * (pg + pb)).max(0.0);
            let ref_red = (ref_rgb[0] - 0.5 * (ref_rgb[1] + ref_rgb[2])).max(0.0);
            let areola_w = smoothstep_f32(ref_red + 8.0, ref_red + 34.0, red_excess);
            let ref_luma = 0.2126 * ref_rgb[0] + 0.7152 * ref_rgb[1] + 0.0722 * ref_rgb[2];
            let luma = 0.2126 * pr + 0.7152 * pg + 0.0722 * pb;
            let shadow_w = smoothstep_f32(ref_luma - 10.0, ref_luma - 55.0, luma);
            let blend = (mask * (0.28 + 0.72 * areola_w.max(shadow_w))).clamp(0.0, 0.96);
            // Keep subtle pore micro-variation relative to smooth baseline while clearing pink/shadow.
            let grain = (luma / ref_luma.max(1.0)).clamp(0.95, 1.05);
            for (c, &rc) in [0_usize, 1, 2].iter().zip(ref_rgb.iter()) {
                let target = (rc * grain).clamp(0.0, 255.0);
                rgba[off + c] = (rgba[off + c] as f32 * (1.0 - blend) + target * blend)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[allow(dead_code)]
fn gaussian_1d(x: f32, center: f32, sigma: f32) -> f32 {
    let d = (x - center) / sigma.max(1e-4);
    (-0.5 * d * d).exp()
}

/// Grounds `ElizaCassan_study.glb` strictly to `y = 0.0` in its true `35.5°` A-pose and builds
/// a calibrated [`AnatomicalBodySegmentDeformer`] matching Eliza's unposed rest proportions so
/// `HandL/R` always owns 100% of thumb and finger vertices during deformation (zero cross-talk
/// with `Pelvis`/`ThighL/R`).
fn prepare_eliza_relaxed_rest_and_deformer(
    submeshes: &[OwnedCharacterSubmesh],
) -> (Vec<OwnedCharacterSubmesh>, AnatomicalBodySegmentDeformer) {
    let grounded: Vec<OwnedCharacterSubmesh> = submeshes
        .iter()
        .map(|sub| {
            let positions: Vec<Vec3> = sub
                .positions
                .iter()
                .map(|&raw_p| Vec3::new(raw_p.x, raw_p.y - ELIZA_BASE_FOOT_Y, raw_p.z))
                .collect();
            OwnedCharacterSubmesh {
                positions,
                ..sub.clone()
            }
        })
        .collect();

    // Anthropometric reference measured directly from `ElizaCassan_body_lod0_mesh` (grounded).
    let ref_meas = BodyMeasurements {
        height_cm: ELIZA_BASE_HEIGHT_M * 100.0,
        chest_cm: 86.0,
        waist_cm: 64.0,
        hips_cm: 91.0,
        inseam_cm: 80.0,
        shoulder_width_cm: 41.0,
        arm_length_cm: 49.0,
    };
    let ref_pheno = AnatomicalPhenotypeParams {
        age_years: 26.0,
        sex_spectrum: 0.08,
        muscle_mass: 0.42,
        body_fat: 0.24,
        bone_frame_robustness: 0.42,
        shoulder_to_hip_ratio: 1.15,
        pelvic_tilt_deg: 3.0,
        ribcage_depth: 0.95,
        abdominal_distension: 0.0,
        posture_arch: 0.06,
        skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(26.0),
    };
    let deformer = AnatomicalBodySegmentDeformer::with_arm_abduction_deg(
        ref_meas,
        ref_pheno,
        ELIZA_REST_ARM_ABDUCTION_DEG,
    );
    (grounded, deformer)
}

/// Rotates deformed `body` arms cleanly downward around each preset's exact shoulder pivot
/// from `35.5°` to `82.0°` below horizontal so thumbs/hands remain 100% rigid and all 6 lineup
/// characters stand side-by-side at `x = -1.75..+1.75 m` with crisp gaps between neighbors.
fn relax_deformed_body_arms(
    subs: &mut [OwnedCharacterSubmesh],
    pheno: &AnatomicalPhenotypeParams,
    meas: &BodyMeasurements,
    min_y_shift: f32,
) {
    let tgt_h = meas.height_cm * 0.01;
    let tgt_inseam = (meas.inseam_cm * 0.01).clamp(tgt_h * 0.28, tgt_h * 0.56);
    let head_h = tgt_h * foreplay_persona::AgeLifecycleStage::head_to_height_ratio(pheno.age_years);
    let chin_y = (tgt_h - head_h).max(tgt_inseam + 0.12 * tgt_h);
    let neck_len = (head_h * 0.34).min(0.078 * tgt_h);
    let neck_base_y = (chin_y - neck_len).max(tgt_inseam + 0.12 * tgt_h);
    let sh_y = neck_base_y - 0.042 * tgt_h - min_y_shift;
    let clav_start_x = 0.025 * (tgt_h / 1.75);
    let sh_x = (meas.shoulder_width_cm * 0.005 * 0.86).max(clav_start_x + 0.05);
    let drop_rad = (ELIZA_LINEUP_ARM_ABDUCTION_DEG - ELIZA_REST_ARM_ABDUCTION_DEG).to_radians();
    let (rest_sin, rest_cos) = ELIZA_REST_ARM_ABDUCTION_DEG.to_radians().sin_cos();
    let arm_scale = (tgt_h / 1.75).clamp(0.85, 1.18);

    for sub in subs.iter_mut() {
        if !sub.name.to_ascii_lowercase().contains("body") {
            continue;
        }
        // Shoulder-axis `(s_along, d_perp)` capsule mask in Eliza's 35.5° A-pose:
        // transitions smoothly right at the ball-and-socket deltoid (`s_along ∈ [-0.03, +0.05]`),
        // staying strictly 1.0 across the ENTIRE cross-section of upper arm, elbow, forearm,
        // wrist, palm, fingers, and thumb (zero bicep twist bulge!), and strictly 0.0 across
        // the entire torso, waist, hips, glutes, and thighs.
        for p in &mut sub.positions {
            let ax = p.x.abs();
            let side = if p.x >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let rx = ax - sh_x;
            let ry = p.y - sh_y;
            let s_along = rx * rest_cos - ry * rest_sin;
            let d_perp = (rx * rest_sin + ry * rest_cos).abs();
            let w_along = smoothstep_f32(-0.025 * arm_scale, 0.045 * arm_scale, s_along);
            let w_perp = 1.0 - smoothstep_f32(0.055 * arm_scale, 0.088 * arm_scale, d_perp);
            let w_torso = smoothstep_f32(sh_x * 0.88, sh_x * 1.02, ax);
            let rot_w = w_along * w_perp * w_torso;
            if rot_w > 1e-4 {
                let piv_x = side * sh_x;
                let angle = -side * drop_rad * rot_w;
                let (s, c) = angle.sin_cos();
                let dx = p.x - piv_x;
                let dy = p.y - sh_y;
                p.x = piv_x + dx * c - dy * s;
                p.y = sh_y + dx * s + dy * c;
            }
        }
        sub.normals = compute_smooth_normals(&sub.positions, &sub.indices);
    }
}

/// Deforms canonical-space [`HairStrand`] curves through [`AnatomicalBodySegmentDeformer`] so
/// crowns stay rigidly locked onto each preset's scaled/arched skull while long locks follow
/// wider/narrower shoulders cleanly.
fn deform_hair_strands(
    base_strands: &[HairStrand],
    deformer: &AnatomicalBodySegmentDeformer,
    pheno: &AnatomicalPhenotypeParams,
    meas: &BodyMeasurements,
    min_y_shift: f32,
) -> Vec<HairStrand> {
    let mut flat_pts = Vec::new();
    let mut flat_nrms = Vec::new();
    for s in base_strands {
        flat_pts.push(s.root_pos);
        flat_nrms.push(s.root_normal);
        for &cp in &s.control_points {
            flat_pts.push(cp);
            flat_nrms.push(s.root_normal);
        }
    }
    let (def_pts, def_nrms) = deformer.deform_mesh(&flat_pts, &flat_nrms, pheno, meas);
    let head_scale = (meas.height_cm / deformer.reference_measurements.height_cm).clamp(0.75, 1.30);

    let mut out = Vec::with_capacity(base_strands.len());
    let mut cursor = 0_usize;
    for s in base_strands {
        let count = 1 + s.control_points.len();
        let mut root_pos = def_pts[cursor];
        root_pos.y -= min_y_shift;
        let root_normal = def_nrms[cursor].normalize_or(s.root_normal);
        let control_points: Vec<Vec3> = def_pts[cursor + 1..cursor + count]
            .iter()
            .map(|&p| Vec3::new(p.x, p.y - min_y_shift, p.z))
            .collect();
        let widths: Vec<f32> = s.widths.iter().map(|&w| w * head_scale).collect();
        cursor += count;
        out.push(HairStrand {
            root_pos,
            root_normal,
            control_points,
            widths,
            tint: s.tint,
        });
    }
    out
}

/// Bakes every strand in `strands` into a `4×4` [`HairCardAtlas`] within the `HeroLod0` quad budget.
fn bake_strands_to_atlas(strands: &[HairStrand], _style: ElizaHairStyle) -> HairCardAtlas {
    let max_seg = strands
        .iter()
        .map(|s| s.control_points.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let max_baked_strands = (32_000 / max_seg).max(1);
    let stride = (strands.len() / max_baked_strands).max(1);
    let clusters: Vec<HairLockCluster> = strands
        .iter()
        .enumerate()
        .step_by(stride)
        .take(max_baked_strands)
        .enumerate()
        .map(|(lock_idx, (strand_idx, _))| HairLockCluster {
            id: lock_idx as u32,
            guide_index: strand_idx,
            strand_indices: vec![strand_idx],
            clump_factor: 0.0,
            curl_amplitude: 0.0,
        })
        .collect();
    StrandToCardBaker::bake_cards(strands, &clusters, 4, 4)
}

/// Builds a matte studio floor plane at `y = 0.0` with soft elliptical contact shadows under each
/// character's feet plus subtle hairline height guide bars behind the 6-character lineup.
fn build_studio_floor_and_guides(
    char_xs: &[f32],
    guide_heights_m: &[f32],
) -> (OwnedCharacterSubmesh, OwnedImageRgba) {
    let half_w = 2.15_f32;
    let z_back = -0.50_f32;
    let z_front = 0.50_f32;

    let mut positions = vec![
        Vec3::new(-half_w, 0.0, z_back),
        Vec3::new(half_w, 0.0, z_back),
        Vec3::new(half_w, 0.0, z_front),
        Vec3::new(-half_w, 0.0, z_front),
    ];
    let mut normals = vec![Vec3::Y; 4];
    let mut uvs = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];
    let mut indices = vec![0_u32, 2, 1, 0, 3, 2];

    // Thin horizontal studio height guide strips at `z = -0.36` spanning all 6 lineup slots.
    for &h in guide_heights_m {
        let base = positions.len() as u32;
        let t = 0.0028_f32;
        let z = -0.36_f32;
        positions.extend_from_slice(&[
            Vec3::new(-2.02, h - t, z),
            Vec3::new(2.02, h - t, z),
            Vec3::new(2.02, h + t, z),
            Vec3::new(-2.02, h + t, z),
        ]);
        normals.extend_from_slice(&[Vec3::Z; 4]);
        uvs.extend_from_slice(&[
            Vec2::new(0.5, 0.01),
            Vec2::new(0.5, 0.01),
            Vec2::new(0.5, 0.01),
            Vec2::new(0.5, 0.01),
        ]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let tex_w = 1024_u32;
    let tex_h = 256_u32;
    let mut bytes = vec![0_u8; (tex_w * tex_h * 4) as usize];
    for py in 0..tex_h {
        let v = py as f32 / (tex_h - 1) as f32;
        let wz = z_back + v * (z_front - z_back);
        for px in 0..tex_w {
            let u = px as f32 / (tex_w - 1) as f32;
            let wx = -half_w + u * (2.0 * half_w);
            let off = ((py * tex_w + px) * 4) as usize;
            if py < 6 {
                // Steel-slate guide color sampled by the hairline height bars.
                bytes[off] = 68;
                bytes[off + 1] = 80;
                bytes[off + 2] = 102;
                bytes[off + 3] = 255;
                continue;
            }
            let r2 = (wx / 2.20).powi(2) + (wz / 0.56).powi(2);
            let vig = (1.0 - 0.52 * r2).clamp(0.32, 1.0);
            let mut ao = 1.0_f32;
            for &cx in char_xs {
                let d2 = ((wx - cx) / 0.25).powi(2) + ((wz - 0.02) / 0.16).powi(2);
                ao *= 1.0 - 0.62 * (-d2 * 1.45).exp();
            }
            // Subtle calibrated studio grid lines every 0.25 m.
            let gx = (wx.abs() * 4.0).fract();
            let gz = (wz.abs() * 4.0).fract();
            let grid = if gx < 0.018 || gx > 0.982 || gz < 0.022 || gz > 0.978 {
                0.06
            } else {
                0.0
            };
            let base = vig * ao;
            let r = ((28.0 * base) + 46.0 * grid).clamp(0.0, 255.0) as u8;
            let g = ((33.0 * base) + 56.0 * grid).clamp(0.0, 255.0) as u8;
            let b = ((44.0 * base) + 72.0 * grid).clamp(0.0, 255.0) as u8;
            bytes[off] = r;
            bytes[off + 1] = g;
            bytes[off + 2] = b;
            bytes[off + 3] = 255;
        }
    }

    (
        OwnedCharacterSubmesh {
            name: "studio_floor_and_guides".to_string(),
            positions,
            normals,
            uvs,
            indices,
            albedo_image_idx: None,
            normal_image_idx: None,
            srmf_image_idx: None,
            raw_base_color_factor: [1.0, 1.0, 1.0, 1.0],
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        },
        OwnedImageRgba {
            bytes,
            width: tex_w,
            height: tex_h,
        },
    )
}

#[allow(dead_code)]
fn build_fullbody_skin_optics(submeshes: &[OwnedCharacterSubmesh]) -> (Vec<f32>, Vec<f32>) {
    let refs: Vec<&OwnedCharacterSubmesh> = submeshes.iter().collect();
    build_fullbody_skin_optics_refs(&refs)
}

fn build_fullbody_skin_optics_refs(submeshes: &[&OwnedCharacterSubmesh]) -> (Vec<f32>, Vec<f32>) {
    let total: usize = submeshes.iter().map(|s| s.positions.len()).sum();
    let mut radii = Vec::with_capacity(total);
    let mut thicknesses = Vec::with_capacity(total);
    for sub in submeshes {
        let name_lc = sub.name.to_ascii_lowercase();
        let is_non_skin =
            sub.is_hair_or_eyelash || name_lc.contains("eye") || name_lc.contains("headgear");
        let is_head = name_lc.contains("head") && !name_lc.contains("headgear");
        for &p in &sub.positions {
            if is_non_skin {
                radii.push(0.05);
                thicknesses.push(0.95);
            } else if is_head {
                let ax = p.x.abs();
                let ear_w = ((ax - 0.068) / 0.04).clamp(0.0, 1.0)
                    * (1.0 - ((p.y - 1.60) / 0.06).abs().clamp(0.0, 1.0));
                let nose_w = ((p.z - 0.095) / 0.045).clamp(0.0, 1.0)
                    * (1.0 - (ax / 0.03).clamp(0.0, 1.0))
                    * (1.0 - ((p.y - 1.59) / 0.05).abs().clamp(0.0, 1.0));
                radii.push((0.48 + 0.42 * ear_w + 0.34 * nose_w).clamp(0.2, 0.96));
                thicknesses.push((0.76 - 0.48 * ear_w - 0.32 * nose_w).clamp(0.18, 0.95));
            } else {
                // Body skin/garment regions get balanced moderate SSS scatter.
                radii.push(0.42);
                thicknesses.push(0.78);
            }
        }
    }
    (radii, thicknesses)
}

fn load_head_mesh(path: &Path) -> Result<LoadedHeadMesh, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let asset = load_glb_or_gltf_bytes(&bytes)?;
    let world_mats = asset.compute_node_world_matrices();

    let (mesh_idx, world_mat) = asset
        .nodes
        .iter()
        .enumerate()
        .find_map(|(i, n)| n.mesh_index.map(|m| (m, world_mats[i])))
        .ok_or("LeePerrySmith.glb contains no mesh node")?;

    let mesh = asset
        .meshes
        .get(mesh_idx)
        .ok_or("mesh index out of bounds in GLB")?;
    let prim = mesh
        .primitives
        .first()
        .ok_or("LeePerrySmith mesh contains no primitives")?;

    let positions: Vec<Vec3> = prim
        .positions
        .iter()
        .map(|&p| world_mat.transform_point3(Vec3::from_array(p)))
        .collect();
    let indices = prim
        .indices
        .clone()
        .unwrap_or_else(|| (0..positions.len() as u32).collect());

    let normals: Vec<Vec3> = if prim.normals.len() == positions.len() {
        prim.normals
            .iter()
            .map(|&n| {
                world_mat
                    .transform_vector3(Vec3::from_array(n))
                    .normalize_or(Vec3::Z)
            })
            .collect()
    } else {
        compute_smooth_normals(&positions, &indices)
    };

    // LeePerrySmith.glb stores OpenGL bottom-up V coordinates while Map-COL.jpg / Normal.jpg
    // are top-down images loaded with row 0 at tex_v = 0.0, so flip V to top-left origin.
    let uvs: Vec<Vec2> = if prim.uvs.len() == positions.len() {
        prim.uvs
            .iter()
            .map(|&uv| Vec2::new(uv[0], 1.0 - uv[1]))
            .collect()
    } else {
        vec![Vec2::ZERO; positions.len()]
    };

    Ok(LoadedHeadMesh {
        positions,
        normals,
        uvs,
        indices,
    })
}

fn compute_smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let e1 = positions[i1] - positions[i0];
        let e2 = positions[i2] - positions[i0];
        let fn_vec = e1.cross(e2);
        accum[i0] += fn_vec;
        accum[i1] += fn_vec;
        accum[i2] += fn_vec;
    }
    accum.into_iter().map(|n| n.normalize_or(Vec3::Z)).collect()
}

fn build_anatomical_skin_optics(positions: &[Vec3]) -> (Vec<f32>, Vec<f32>) {
    let mut radii = Vec::with_capacity(positions.len());
    let mut thicknesses = Vec::with_capacity(positions.len());
    for &p in positions {
        let ax = p.x.abs();
        // Ears: outer sides near eye height are thin with strong warm SSS backscatter.
        let ear_w = ((ax - 1.35) / 0.85).clamp(0.0, 1.0)
            * (1.0 - ((p.y - 0.7) / 1.45).abs().clamp(0.0, 1.0))
            * (1.0 - ((p.z + 0.1) / 1.6).abs().clamp(0.0, 1.0));
        // Nose tip & bridge: elevated subsurface diffusion.
        let nose_w = ((p.z - 1.65) / 0.95).clamp(0.0, 1.0)
            * (1.0 - (ax / 0.55).clamp(0.0, 1.0))
            * (1.0 - ((p.y - 0.95) / 1.0).abs().clamp(0.0, 1.0));
        // Cheeks & lips: moderate-high dermal scatter.
        let cheek_w = ((p.z - 0.7) / 1.2).clamp(0.0, 1.0)
            * (1.0 - ((ax - 0.95) / 0.75).abs().clamp(0.0, 1.0))
            * (1.0 - ((p.y - 0.4) / 1.2).abs().clamp(0.0, 1.0));

        let scatter = (0.46 + 0.46 * ear_w + 0.40 * nose_w + 0.30 * cheek_w).clamp(0.15, 0.98);
        let thickness = (0.78 - 0.54 * ear_w - 0.38 * nose_w - 0.24 * cheek_w).clamp(0.15, 0.95);
        radii.push(scatter);
        thicknesses.push(thickness);
    }
    (radii, thicknesses)
}

struct PersonaHairTelemetry {
    tube_count: usize,
    follicle_count: usize,
    xpbd_steps: u32,
    max_xpbd_displacement_m: f32,
    lock_count: usize,
}

/// Measured elliptical radii `(rx, rz_front, rz_back)` of `ElizaCassan_head_lod0_mesh` around
/// `cranium_center = (0, 1.622, 0.028)` at unshifted world height `y_un`.
fn eliza_skull_radii(y_un: f32) -> (f32, f32, f32) {
    // `(y, rx, rz_front, rz_back)` sampled directly from `ElizaCassan_head_lod0_mesh` (ears excluded).
    const KNOTS: [(f32, f32, f32, f32); 10] = [
        (1.550, 0.060, 0.080, 0.076),
        (1.590, 0.070, 0.090, 0.088),
        (1.620, 0.075, 0.094, 0.095),
        (1.640, 0.075, 0.094, 0.096),
        (1.660, 0.074, 0.091, 0.094),
        (1.680, 0.068, 0.085, 0.087),
        (1.700, 0.058, 0.073, 0.076),
        (1.710, 0.049, 0.056, 0.065),
        (1.718, 0.039, 0.040, 0.052),
        (1.721, 0.016, 0.024, 0.024),
    ];
    if y_un <= KNOTS[0].0 {
        return (KNOTS[0].1, KNOTS[0].2, KNOTS[0].3);
    }
    for w in KNOTS.windows(2) {
        if y_un <= w[1].0 {
            let t = (y_un - w[0].0) / (w[1].0 - w[0].0).max(1e-5);
            return (
                w[0].1 + (w[1].1 - w[0].1) * t,
                w[0].2 + (w[1].2 - w[0].2) * t,
                w[0].3 + (w[1].3 - w[0].3) * t,
            );
        }
    }
    (KNOTS[9].1, KNOTS[9].2, KNOTS[9].3)
}

/// Finds the exact skull surface height `y_un` at `(x, z)` along the upper dome (`>= 1.600`),
/// offset outward by `pad` meters along the dome normal so roots hug `+2..4 mm` off the mesh.
fn eliza_dome_point(cranium_center: Vec3, y_offset: f32, x: f32, z: f32, pad: f32) -> Vec3 {
    let dz = z - cranium_center.z;
    let mut best_y = 1.620_f32;
    for step in 0..=40 {
        let y_try = 1.7205 - (step as f32 / 40.0) * 0.120;
        let (rx, rz_f, rz_b) = eliza_skull_radii(y_try);
        let rz = if dz >= 0.0 { rz_f } else { rz_b };
        let r2 = (x / (rx + pad)).powi(2) + (dz / (rz + pad)).powi(2);
        if r2 <= 1.0 {
            best_y = y_try;
            break;
        }
    }
    let y_out = best_y
        + if best_y > 1.695 {
            pad * 0.85
        } else {
            pad * 0.35
        };
    Vec3::new(x, y_out + y_offset, z)
}

/// Point on the measured skull ring at unshifted height `y_un` and azimuth `theta`
/// (`0` = front `+Z`, `±π/2` = sides `±X`, `±π` = back `-Z`), expanded by `pad` meters.
fn eliza_ring_point(cranium_center: Vec3, y_offset: f32, y_un: f32, theta: f32, pad: f32) -> Vec3 {
    let (rx, rz_f, rz_b) = eliza_skull_radii(y_un);
    let ct = theta.cos();
    let st = theta.sin();
    let rz = if ct >= 0.0 { rz_f } else { rz_b };
    Vec3::new(
        (rx + pad) * st,
        y_un + y_offset,
        cranium_center.z + (rz + pad) * ct,
    )
}

/// Builds Tonic-style [`HairGuideTube`] rings around `ElizaCassan_head_lod0_mesh` with overlapping
/// roots right along the part line (or crown apex for curls), zero bald strip, and clean eye/brow
/// clearance. Populates smooth child strands via `tube.populate_strands(seed)` + [`GroomNodeGraph`]
/// + light GPU FTL-XPBD settling + `StrandToCardBaker::bake_cards(..., 4, 4)`.
fn build_eliza_scalp_hair_and_bake(
    gpu: &WgpuRenderDevice,
    head_positions: &[Vec3],
    _head_normals: &[Vec3],
    _head_indices: &[u32],
    style: ElizaHairStyle,
) -> Result<
    (
        Vec<HairStrand>,
        HairCardAtlas,
        HairVolumeVoxelGrid,
        PersonaHairTelemetry,
    ),
    Box<dyn Error>,
> {
    // Detect whether feet were shifted to y=0 (head_min_y ~1.3691 vs raw ~1.3637).
    let head_min_y = head_positions
        .iter()
        .map(|p| p.y)
        .fold(f32::INFINITY, f32::min);
    let y_base_offset = if (head_min_y - 1.3637).abs() > 0.0025 {
        head_min_y - 1.3637
    } else {
        0.0
    };
    let cranium_center = Vec3::new(0.0, 1.622 + y_base_offset, 0.028);
    let pal = style.palette();
    let strand_tint = Vec3::from_array(pal.base_color);

    let (part_x, has_part): (f32, bool) = match style {
        ElizaHairStyle::AuburnWaves => (0.010, true),
        ElizaHairStyle::BlondeBob => (0.024, true),
        ElizaHairStyle::BlackCurls => (0.0, false),
        ElizaHairStyle::MaleSilverDark
        | ElizaHairStyle::MaleEspresso
        | ElizaHairStyle::MaleWarmBrown => (-0.018, true),
    };
    let is_male = style.is_male_cut();

    let (tubes, tube_side_signs, base_card_width, tip_card_width, seed_base) =
        build_eliza_hair_guide_tubes(style, cranium_center, y_base_offset, part_x);
    let tube_count = tubes.len();

    let mut all_strands: Vec<HairStrand> = Vec::with_capacity(tube_count * 16);
    let mut all_attrs: Vec<HairCurveXpbdAttrs> = Vec::with_capacity(tube_count * 16);
    let mut strand_sides: Vec<f32> = Vec::with_capacity(tube_count * 16);

    for (t_idx, (tube, &side_sign)) in tubes.iter().zip(tube_side_signs.iter()).enumerate() {
        let mut children = tube.populate_strands(seed_base ^ ((t_idx as u64) * 0x9E37_79B9));
        let segs_max = children
            .first()
            .map(|s| s.control_points.len())
            .unwrap_or(1)
            .max(1);
        for (s_i, strand) in children.iter_mut().enumerate() {
            // Keep hair cards oriented tangentially around the curved cranium instead of edge-on
            // (HairGuideTube::populate_strands initializes root_normal to tangent).
            let radial = (strand.root_pos - cranium_center).normalize_or(Vec3::Y);
            let tangent = strand
                .control_points
                .first()
                .map(|&p1| (p1 - strand.root_pos).normalize_or(Vec3::NEG_Y))
                .unwrap_or(Vec3::NEG_Y);
            let side_axis = tangent.cross(radial).normalize_or(Vec3::X);
            let h = (((t_idx * 37 + s_i * 13) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56)
                as f32
                / 255.0;
            let roll = (h - 0.5)
                * if style == ElizaHairStyle::BlackCurls {
                    0.42
                } else {
                    0.18
                };
            strand.root_normal =
                (radial * roll.cos() + side_axis * roll.sin()).normalize_or(radial);

            // Size slender ribbons for the 1024x1024 4x4 HairCardTextureAtlas so curves wrap
            // smoothly around the skull with zero boxy quad corners (just like LeePerrySmith).
            let w_jitter = 0.86 + 0.28 * h;
            let pt_count = strand.control_points.len() + 1;
            strand.widths = (0..pt_count)
                .map(|k| {
                    let u = k as f32 / (pt_count - 1).max(1) as f32;
                    let swell = 1.0 + 0.12 * (u * std::f32::consts::PI).sin();
                    let w = (base_card_width + (tip_card_width - base_card_width) * u * u) * swell;
                    w * w_jitter
                })
                .collect();
            strand.tint = strand_tint * (0.90 + 0.20 * h);

            // Enforce clean skull/brow/cheek clearance along every Catmull-Rom sample.
            for (k, cp) in strand.control_points.iter_mut().enumerate() {
                let u = (k + 1) as f32 / segs_max as f32;
                let skull_pad = match style {
                    ElizaHairStyle::BlackCurls => 0.003 + 0.009 * (u * std::f32::consts::PI).sin(),
                    ElizaHairStyle::AuburnWaves => {
                        0.002 + 0.0035 * (u * std::f32::consts::PI).sin()
                    }
                    ElizaHairStyle::BlondeBob => 0.002 + 0.0025 * (u * std::f32::consts::PI).sin(),
                    _ => 0.002 + 0.0025 * (u * std::f32::consts::PI).sin(),
                };
                *cp = project_eliza_hair_collider(
                    *cp,
                    cranium_center,
                    y_base_offset,
                    side_sign,
                    skull_pad,
                    style,
                );
            }
            all_attrs.push(HairCurveXpbdAttrs {
                tie_group: 0,
                tail_u: 0.0,
                structure_id: t_idx as u16,
                surface_hold: if is_male { 0.85 } else { 0.78 },
            });
            strand_sides.push(side_sign);
        }
        all_strands.extend(children);
    }

    // Evaluate GroomNodeGraph separately per side (`left` vs `right`) with gentle smooth curl
    // modulation — the baked 1024x1024 4x4 HairCardTextureAtlas provides crisp fine fiber waves!
    let mut graph = GroomNodeGraph::new();
    graph.push_node_with_blend(
        "Guide Lock Cohesion",
        match style {
            ElizaHairStyle::AuburnWaves => 0.20,
            ElizaHairStyle::BlondeBob => 0.18,
            ElizaHairStyle::BlackCurls => 0.16,
            _ => 0.20,
        },
        GroomModifierKind::MultiLevelClump {
            levels: 2,
            clump_strength: 0.16,
            tip_tightness: if style == ElizaHairStyle::BlondeBob {
                0.50
            } else {
                0.40
            },
        },
    );
    match style {
        ElizaHairStyle::AuburnWaves => {
            graph.push_node_with_blend(
                "Soft Wave Flow",
                0.35,
                GroomModifierKind::Curl {
                    amplitude: 0.0016,
                    frequency: 1.5,
                    phase: 0.35,
                },
            );
        }
        ElizaHairStyle::BlondeBob => {
            graph.push_node_with_blend(
                "Sleek Bob Curve",
                0.18,
                GroomModifierKind::Curl {
                    amplitude: 0.0005,
                    frequency: 1.0,
                    phase: 0.15,
                },
            );
        }
        ElizaHairStyle::BlackCurls => {
            graph.push_node_with_blend(
                "Natural Soft Coils",
                0.40,
                GroomModifierKind::Curl {
                    amplitude: 0.0020,
                    frequency: 2.2,
                    phase: 0.20,
                },
            );
        }
        ElizaHairStyle::MaleSilverDark => {
            graph.push_node_with_blend(
                "Short Texture",
                0.20,
                GroomModifierKind::Curl {
                    amplitude: 0.0006,
                    frequency: 1.2,
                    phase: 0.25,
                },
            );
            graph.push_node(
                "Silver Melanin Shift",
                GroomModifierKind::HairAgingMelanin {
                    age_factor: 0.72,
                    gray_ratio: 0.55,
                },
            );
        }
        ElizaHairStyle::MaleEspresso | ElizaHairStyle::MaleWarmBrown => {
            graph.push_node_with_blend(
                "Short Texture",
                0.20,
                GroomModifierKind::Curl {
                    amplitude: 0.0006,
                    frequency: 1.2,
                    phase: 0.18,
                },
            );
        }
    }

    let mut left_s = Vec::new();
    let mut left_a = Vec::new();
    let mut right_s = Vec::new();
    let mut right_a = Vec::new();
    for ((s, a), side) in all_strands
        .into_iter()
        .zip(all_attrs.into_iter())
        .zip(strand_sides.into_iter())
    {
        if side < 0.0 {
            left_s.push(s);
            left_a.push(a);
        } else {
            right_s.push(s);
            right_a.push(a);
        }
    }

    let mut groomed_strands = Vec::with_capacity(left_s.len() + right_s.len());
    let mut groomed_attrs = Vec::with_capacity(left_a.len() + right_a.len());
    let mut groomed_sides = Vec::with_capacity(left_s.len() + right_s.len());
    for (side_sign, gs, ats) in [(-1.0_f32, left_s, left_a), (1.0_f32, right_s, right_a)] {
        if gs.is_empty() {
            continue;
        }
        let (zs, za) = graph.evaluate_with_xpbd_attrs(&gs, &ats);
        let n = zs.len();
        groomed_strands.extend(zs);
        groomed_attrs.extend(za);
        groomed_sides.extend(std::iter::repeat_n(side_sign, n));
    }

    for (s, &side_sign) in groomed_strands.iter_mut().zip(groomed_sides.iter()) {
        let segs = s.control_points.len().max(1);
        for (k, cp) in s.control_points.iter_mut().enumerate() {
            let u = (k + 1) as f32 / segs as f32;
            let skull_pad = if style == ElizaHairStyle::BlackCurls {
                0.003 + 0.009 * (u * std::f32::consts::PI).sin()
            } else {
                0.002 + 0.0035 * (u * std::f32::consts::PI).sin()
            };
            *cp = project_eliza_hair_collider(
                *cp,
                cranium_center,
                y_base_offset,
                side_sign,
                skull_pad,
                style,
            );
        }
    }

    // Light GPU FTL-XPBD pass preserves sculpted HairGuideTube silhouettes while adding natural settle.
    let voxel_grid =
        HairVolumeVoxelGrid::from_strands(&groomed_strands, [8, 8, 8], 0.04, 1.5, 10.0);
    let mut xpbd_steps = 0_u32;
    let mut max_disp = 0.0_f32;
    if let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) {
        let hair_sim = PersonaHairGpuPipeline::new(device, wgpu::TextureFormat::Rgba16Float)?;
        let mut upload =
            PersonaHairGpuPipeline::pack_xpbd_upload(&groomed_strands, &groomed_attrs, &voxel_grid);
        let initial_pos: Vec<Vec3> = upload
            .particles
            .iter()
            .map(|p| Vec3::new(p.pos_inv_mass[0], p.pos_inv_mass[1], p.pos_inv_mass[2]))
            .collect();
        let head_sim_uniforms = HairXpbdSimUniformsGpu {
            dt_substep_gravity_damping: [1.0 / 60.0, 2.0, -9.81, 0.90],
            wind_and_stiffness: [0.0, 0.0, -0.002, 0.72],
            voxel_bounds_min_pressure: [
                voxel_grid.bounds_min.x,
                voxel_grid.bounds_min.y,
                voxel_grid.bounds_min.z,
                0.010,
            ],
            voxel_bounds_max_hold: [
                voxel_grid.bounds_max.x,
                voxel_grid.bounds_max.y,
                voxel_grid.bounds_max.z,
                0.92,
            ],
            voxel_dims_and_counts: [
                voxel_grid.dims[0],
                voxel_grid.dims[1],
                voxel_grid.dims[2],
                upload.strand_count,
            ],
            collider_sphere: [cranium_center.x, cranium_center.y, cranium_center.z, 0.072],
            tie_anchor_pos_stiffness: [0.0, cranium_center.y + 0.02, -0.11, 0.0],
        };
        let sim_iters = if style == ElizaHairStyle::AuburnWaves {
            2_u32
        } else {
            1_u32
        };
        for _ in 0..sim_iters {
            hair_sim.dispatch_ftl_xpbd_step(device, queue, &head_sim_uniforms, &mut upload)?;
            xpbd_steps += 1;
        }
        let blend_settle = match style {
            ElizaHairStyle::AuburnWaves => 0.14,
            ElizaHairStyle::BlondeBob => 0.08,
            ElizaHairStyle::BlackCurls => 0.06,
            _ => 0.08,
        };
        for ((strand, &side_sign), meta) in groomed_strands
            .iter_mut()
            .zip(groomed_sides.iter())
            .zip(upload.strand_meta.iter())
        {
            let first = meta.first_particle as usize;
            let count = meta.point_count as usize;
            for local_i in 1..count {
                let p_idx = first + local_i;
                let u = local_i as f32 / (count - 1).max(1) as f32;
                let skull_pad = if style == ElizaHairStyle::BlackCurls {
                    0.003 + 0.009 * (u * std::f32::consts::PI).sin()
                } else {
                    0.002 + 0.0035 * (u * std::f32::consts::PI).sin()
                };
                if let (Some(part), Some(cp)) = (
                    upload.particles.get(p_idx),
                    strand.control_points.get_mut(local_i - 1),
                ) {
                    let settled = Vec3::new(
                        part.pos_inv_mass[0],
                        part.pos_inv_mass[1],
                        part.pos_inv_mass[2],
                    );
                    if settled.is_finite() {
                        max_disp = max_disp.max(settled.distance(initial_pos[p_idx]));
                        let blended =
                            cp.lerp(settled, blend_settle * smoothstep_f32(0.25, 0.80, u));
                        *cp = project_eliza_hair_collider(
                            blended,
                            cranium_center,
                            y_base_offset,
                            side_sign,
                            skull_pad,
                            style,
                        );
                    }
                }
            }
        }
    }

    // Re-orient root normals outward after XPBD/GroomNodeGraph if part was absent/shifted.
    for (s_idx, s) in groomed_strands.iter_mut().enumerate() {
        let radial = (s.root_pos - cranium_center).normalize_or(Vec3::Y);
        if s.root_normal.dot(radial) < 0.35 {
            let tangent = s
                .control_points
                .first()
                .map(|&p1| (p1 - s.root_pos).normalize_or(Vec3::NEG_Y))
                .unwrap_or(Vec3::NEG_Y);
            let side_axis = tangent.cross(radial).normalize_or(Vec3::X);
            let h = ((s_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as f32 / 255.0;
            let roll = (h - 0.5) * if has_part { 0.32 } else { 0.65 };
            s.root_normal = (radial * roll.cos() + side_axis * roll.sin()).normalize_or(radial);
        }
    }

    // ~5x interpolated micro-strands: 1,060-1,192 groomed strands at 0.2-0.4 mm let
    // scalp show at the crown and part line. Children follow their guide's groom
    // and fan into the gaps, then go through the same skull collider.
    const HERO_DENSIFY: usize = 5;
    let mut groomed_strands =
        densify_hero_strands(&groomed_strands, HERO_DENSIFY, 0.0035, seed_base ^ 0xD3A5_17F0);
    for (i, s) in groomed_strands.iter_mut().enumerate() {
        if i % HERO_DENSIFY == 0 {
            continue;
        }
        let side_sign = groomed_sides
            .get(i / HERO_DENSIFY)
            .copied()
            .unwrap_or(s.root_pos.x.signum());
        let segs = s.control_points.len().max(1);
        for (k, cp) in s.control_points.iter_mut().enumerate() {
            let u = (k + 1) as f32 / segs as f32;
            let skull_pad = if style == ElizaHairStyle::BlackCurls {
                0.003 + 0.009 * (u * std::f32::consts::PI).sin()
            } else {
                0.002 + 0.0035 * (u * std::f32::consts::PI).sin()
            };
            *cp = project_eliza_hair_collider(
                *cp,
                cranium_center,
                y_base_offset,
                side_sign,
                skull_pad,
                style,
            );
        }
    }

    let settled_voxel_grid =
        HairVolumeVoxelGrid::from_strands(&groomed_strands, [12, 12, 12], 0.06, 0.02, 8.0);
    let atlas = bake_strands_to_atlas(&groomed_strands, style);
    let _ = part_x;
    Ok((
        groomed_strands,
        atlas,
        settled_voxel_grid,
        PersonaHairTelemetry {
            tube_count,
            follicle_count: tube_count,
            xpbd_steps,
            max_xpbd_displacement_m: max_disp,
            lock_count: tube_count,
        },
    ))
}

/// Constructs overlapping Tonic-style crown, temple, side, and nape [`HairGuideTube`] rings
/// around `ElizaCassan_head_lod0_mesh` (`cranium_center = (0, 1.622, 0.028)`).
///
/// Uses smooth skull-hugging Catmull-Rom arcs with slender overlapping ribbons and gentle 3D
/// curl turns so the `1024×1024` `HairCardTextureAtlas` provides silky strand detail with zero
/// origami quad corners, zero bald part seam, and clean eye/brow clearance.
fn build_eliza_hair_guide_tubes(
    style: ElizaHairStyle,
    cranium_center: Vec3,
    y_off: f32,
    part_x: f32,
) -> (Vec<HairGuideTube>, Vec<f32>, f32, f32, u64) {
    let mut tubes = Vec::new();
    let mut side_signs = Vec::new();

    match style {
        ElizaHairStyle::AuburnWaves => {
            // 13 paired crown tubes rooted cleanly along `part_x + side * 0.0005` (non-crossing
            // so there is zero sharp shadow seam, while overlapping radii keep zero bald strip!).
            let z_samples = 13_usize;
            for i in 0..z_samples {
                let ft = i as f32 / (z_samples - 1) as f32;
                let z0 = 0.104 - ft * 0.148;
                let tip_y = 1.375 - 0.025 * ft;
                let wave_phase = (i as f32 * 0.85).sin() * 0.005;
                for side in [-1.0_f32, 1.0_f32] {
                    // Frame forehead smoothly at ~49° (clears brows cleanly with natural hairline).
                    let th_temple = side * (0.86 + ft * 1.90);
                    let root =
                        eliza_dome_point(cranium_center, y_off, part_x + side * 0.0005, z0, 0.003);
                    // Rounded crown lift avoids a sharp center roof ridge between left and right sides.
                    let dome_base = eliza_dome_point(
                        cranium_center,
                        y_off,
                        part_x + side * (0.026 + 0.010 * (1.0 - ft * 0.3)),
                        z0 - 0.005 - 0.012 * ft,
                        0.0045,
                    );
                    let p_dome =
                        Vec3::new(dome_base.x, dome_base.y.max(root.y - 0.002), dome_base.z);
                    let p_parietal = eliza_ring_point(
                        cranium_center,
                        y_off,
                        1.666 - 0.008 * ft,
                        th_temple,
                        0.005,
                    );
                    let p_temple =
                        eliza_ring_point(cranium_center, y_off, 1.610, th_temple * 1.02, 0.008);
                    let is_front_drape = th_temple.cos() > 0.0;
                    let lower_x = p_temple.x * 1.06 + side * (0.006 * (1.0 - ft)) + wave_phase;
                    // Route front locks smoothly in front of clavicle (`z >= 0.088`) and back locks
                    // smoothly behind shoulders (`z <= -0.092`) along the ENTIRE drop — zero kink!
                    let lower_z = if is_front_drape {
                        p_temple.z.max(0.082) + 0.008
                    } else {
                        p_temple.z.min(-0.082) - 0.008
                    };
                    let p_neck = Vec3::new(
                        lower_x + side * 0.006,
                        1.520 + y_off,
                        p_temple.z + (lower_z - p_temple.z) * 0.45,
                    );
                    let p_shoulder = Vec3::new(
                        lower_x * 1.06 - wave_phase - side * 0.004,
                        1.438 + y_off,
                        p_temple.z + (lower_z - p_temple.z) * 0.85,
                    );
                    let tip = Vec3::new(
                        lower_x * 1.12 + wave_phase + side * 0.005,
                        tip_y + y_off,
                        lower_z,
                    );
                    tubes.push(HairGuideTube {
                        control_points: vec![
                            root, p_dome, p_parietal, p_temple, p_neck, p_shoulder, tip,
                        ],
                        radii: vec![0.014, 0.016, 0.017, 0.018, 0.019, 0.017, 0.012],
                        strand_count: 26,
                        curl_turns: 1.05,
                        curl_amp: 0.0038,
                    });
                    side_signs.push(side);
                }
            }
            // Mid-scalp, temple & nape fill ring (18 tubes).
            let ring_angles_deg: [f32; 18] = [
                -56.0, -70.0, -84.0, -100.0, -118.0, -136.0, -154.0, -168.0, -179.0, 179.0, 168.0,
                154.0, 136.0, 118.0, 100.0, 84.0, 70.0, 56.0,
            ];
            for (i, &deg) in ring_angles_deg.iter().enumerate() {
                let th = deg.to_radians();
                let side = if deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let frontness = th.cos().max(0.0);
                let root = eliza_ring_point(
                    cranium_center,
                    y_off,
                    1.662 - 0.014 * (1.0 - frontness),
                    th,
                    0.0025,
                );
                let mid = eliza_ring_point(cranium_center, y_off, 1.600, th * 1.02, 0.007);
                let jaw = eliza_ring_point(cranium_center, y_off, 1.525, th * 1.03, 0.012);
                let wave = ((i as f32 * 1.2).cos()) * 0.004;
                let low_z = if th.cos() > 0.0 {
                    jaw.z.max(0.088)
                } else {
                    jaw.z.min(-0.094)
                };
                tubes.push(HairGuideTube {
                    control_points: vec![
                        root,
                        mid,
                        Vec3::new(jaw.x, 1.520 + y_off, low_z * 0.96),
                        Vec3::new(jaw.x * 1.08 - wave, 1.435 + y_off, low_z * 1.03),
                        Vec3::new(
                            jaw.x * 1.12 + wave,
                            (1.365 - 0.020 * ((i % 3) as f32 * 0.5)) + y_off,
                            low_z * 1.05,
                        ),
                    ],
                    radii: vec![0.014, 0.016, 0.017, 0.015, 0.010],
                    strand_count: 24,
                    curl_turns: 0.65,
                    curl_amp: 0.0022,
                });
                side_signs.push(side);
            }
            (tubes, side_signs, 0.011, 0.007, 2026)
        }
        ElizaHairStyle::BlondeBob => {
            // Sleek chin-length side-parted bob (part_x = 0.024), zero blocky bangs shelf & zero facets!
            let z_samples = 13_usize;
            for i in 0..z_samples {
                let ft = i as f32 / (z_samples - 1) as f32;
                let z0 = 0.102 - ft * 0.146;
                for side in [-1.0_f32, 1.0_f32] {
                    let th_temple = side * (0.88 + ft * 1.88);
                    let root =
                        eliza_dome_point(cranium_center, y_off, part_x + side * 0.0005, z0, 0.003);
                    let dome_base = eliza_dome_point(
                        cranium_center,
                        y_off,
                        part_x + side * (0.026 + 0.010 * (1.0 - ft * 0.3)),
                        z0 - 0.005 - 0.012 * ft,
                        0.0045,
                    );
                    let p_dome =
                        Vec3::new(dome_base.x, dome_base.y.max(root.y - 0.002), dome_base.z);
                    let p_parietal = eliza_ring_point(
                        cranium_center,
                        y_off,
                        1.664 - 0.008 * ft,
                        th_temple,
                        0.005,
                    );
                    let p_temple =
                        eliza_ring_point(cranium_center, y_off, 1.608, th_temple * 1.01, 0.007);
                    let p_cheek =
                        eliza_ring_point(cranium_center, y_off, 1.560, th_temple * 1.01, 0.007);
                    let tip_y = 1.506 + 0.012 * (1.0 - ft);
                    // Graceful inward C-curve tuck at the chin tips.
                    let tip = Vec3::new(p_cheek.x * 0.92, tip_y + y_off, p_cheek.z * 0.95);
                    tubes.push(HairGuideTube {
                        control_points: vec![root, p_dome, p_parietal, p_temple, p_cheek, tip],
                        radii: vec![0.013, 0.015, 0.016, 0.016, 0.014, 0.010],
                        strand_count: 26,
                        curl_turns: 0.12,
                        curl_amp: 0.0008,
                    });
                    side_signs.push(side);
                }
            }
            let ring_angles_deg: [f32; 16] = [
                -56.0, -72.0, -90.0, -110.0, -130.0, -148.0, -164.0, -177.0, 177.0, 164.0, 148.0,
                130.0, 110.0, 90.0, 72.0, 56.0,
            ];
            for &deg in &ring_angles_deg {
                let th = deg.to_radians();
                let side = if deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let frontness = th.cos().max(0.0);
                let root = eliza_ring_point(
                    cranium_center,
                    y_off,
                    1.664 - 0.014 * (1.0 - frontness),
                    th,
                    0.0025,
                );
                let mid = eliza_ring_point(cranium_center, y_off, 1.602, th * 1.01, 0.006);
                let tuck_base = eliza_ring_point(cranium_center, y_off, 1.555, th, 0.005);
                let tip_y = 1.500 + 0.012 * frontness;
                tubes.push(HairGuideTube {
                    control_points: vec![
                        root,
                        mid,
                        tuck_base,
                        Vec3::new(tuck_base.x * 0.90, tip_y + y_off, tuck_base.z * 0.94),
                    ],
                    radii: vec![0.013, 0.015, 0.014, 0.009],
                    strand_count: 24,
                    curl_turns: 0.12,
                    curl_amp: 0.0007,
                });
                side_signs.push(side);
            }
            (tubes, side_signs, 0.010, 0.006, 4099)
        }
        ElizaHairStyle::BlackCurls => {
            // Smooth rounded crown-apex radial halo rings (gentle 3D coils; atlas tiles supply
            // crisp fine tight ringlet texture without sharp origami card corners!).
            for i in 0..8_usize {
                let th = (i as f32 / 8.0) * std::f32::consts::TAU;
                let side = if th.sin() >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let root = eliza_dome_point(
                    cranium_center,
                    y_off,
                    0.008 * th.sin(),
                    cranium_center.z + 0.008 * th.cos(),
                    0.003,
                );
                let is_front = th.cos() > 0.35;
                let mid1 = eliza_ring_point(cranium_center, y_off, 1.706, th, 0.016);
                let mid2 = eliza_ring_point(
                    cranium_center,
                    y_off,
                    if is_front { 1.676 } else { 1.656 },
                    if is_front {
                        th.signum() * th.abs().max(0.45)
                    } else {
                        th
                    },
                    0.022,
                );
                let tip = eliza_ring_point(
                    cranium_center,
                    y_off,
                    if is_front { 1.650 } else { 1.595 },
                    if is_front {
                        th.signum() * th.abs().max(0.65)
                    } else {
                        th
                    },
                    0.024,
                );
                tubes.push(HairGuideTube {
                    control_points: vec![root, mid1, mid2, tip],
                    radii: vec![0.017, 0.020, 0.022, 0.017],
                    strand_count: 28,
                    curl_turns: 0.95,
                    curl_amp: 0.0038,
                });
                side_signs.push(side);
            }
            for i in 0..12_usize {
                let th = (i as f32 / 12.0) * std::f32::consts::TAU + 0.14;
                let th_s = (th + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                let side = if th_s >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let is_front = th_s.abs() < 0.72;
                let root = eliza_ring_point(cranium_center, y_off, 1.700, th_s, 0.003);
                let mid_th = if is_front {
                    th_s.signum() * th_s.abs().max(0.58)
                } else {
                    th_s
                };
                let mid1 = eliza_ring_point(
                    cranium_center,
                    y_off,
                    if is_front { 1.676 } else { 1.662 },
                    mid_th,
                    0.020,
                );
                let mid2 = eliza_ring_point(
                    cranium_center,
                    y_off,
                    if is_front { 1.652 } else { 1.608 },
                    if is_front {
                        th_s.signum() * th_s.abs().max(0.88)
                    } else {
                        th_s
                    },
                    0.025,
                );
                let tip = eliza_ring_point(
                    cranium_center,
                    y_off,
                    if is_front { 1.646 } else { 1.548 },
                    if is_front {
                        th_s.signum() * th_s.abs().max(0.95)
                    } else {
                        th_s
                    },
                    0.021,
                );
                tubes.push(HairGuideTube {
                    control_points: vec![root, mid1, mid2, tip],
                    radii: vec![0.016, 0.021, 0.022, 0.016],
                    strand_count: 28,
                    curl_turns: 1.05,
                    curl_amp: 0.0040,
                });
                side_signs.push(side);
            }
            let mid_degs: [f32; 14] = [
                -56.0, -74.0, -94.0, -114.0, -134.0, -156.0, -174.0, 174.0, 156.0, 134.0, 114.0,
                94.0, 74.0, 56.0,
            ];
            for &deg in &mid_degs {
                let th = deg.to_radians();
                let side = if deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let root = eliza_ring_point(cranium_center, y_off, 1.662, th, 0.003);
                let mid = eliza_ring_point(cranium_center, y_off, 1.612, th * 1.02, 0.022);
                let low = eliza_ring_point(cranium_center, y_off, 1.552, th, 0.020);
                let tip = eliza_ring_point(cranium_center, y_off, 1.515, th, 0.015);
                tubes.push(HairGuideTube {
                    control_points: vec![root, mid, low, tip],
                    radii: vec![0.016, 0.020, 0.020, 0.014],
                    strand_count: 28,
                    curl_turns: 0.90,
                    curl_amp: 0.0036,
                });
                side_signs.push(side);
            }
            let nape_degs: [f32; 10] = [
                -86.0, -108.0, -130.0, -152.0, -170.0, 170.0, 152.0, 130.0, 108.0, 86.0,
            ];
            for &deg in &nape_degs {
                let th = deg.to_radians();
                let side = if deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let root = eliza_ring_point(cranium_center, y_off, 1.618, th, 0.003);
                let mid = eliza_ring_point(cranium_center, y_off, 1.572, th, 0.016);
                let tip = eliza_ring_point(cranium_center, y_off, 1.520, th, 0.011);
                tubes.push(HairGuideTube {
                    control_points: vec![root, mid, tip],
                    radii: vec![0.015, 0.018, 0.013],
                    strand_count: 24,
                    curl_turns: 0.80,
                    curl_amp: 0.0030,
                });
                side_signs.push(side);
            }
            (tubes, side_signs, 0.011, 0.007, 7077)
        }
        ElizaHairStyle::MaleSilverDark
        | ElizaHairStyle::MaleEspresso
        | ElizaHairStyle::MaleWarmBrown => {
            // Classic short swept-back masculine crop with lowered hairline (`z0 = 0.094`) and
            // seamless temple/sideburn bridge tubes (zero receding bald temple cutouts!).
            let z_samples = 12_usize;
            for i in 0..z_samples {
                let ft = i as f32 / (z_samples - 1) as f32;
                let z0 = 0.094 - ft * 0.136;
                for side in [-1.0_f32, 1.0_f32] {
                    let th_end = side * (0.95 + ft * 1.95);
                    let root =
                        eliza_dome_point(cranium_center, y_off, part_x + side * 0.0005, z0, 0.0025);
                    let arch = eliza_dome_point(
                        cranium_center,
                        y_off,
                        part_x + side * (0.042 + 0.012 * (1.0 - ft * 0.4)),
                        z0 - 0.018,
                        0.0035,
                    );
                    let tip =
                        eliza_ring_point(cranium_center, y_off, 1.652 - 0.056 * ft, th_end, 0.003);
                    tubes.push(HairGuideTube {
                        control_points: vec![root, arch, tip],
                        radii: vec![0.014, 0.015, 0.011],
                        strand_count: 24,
                        curl_turns: 0.18,
                        curl_amp: 0.0010,
                    });
                    side_signs.push(side);
                }
            }
            let side_degs: [f32; 16] = [
                -54.0, -68.0, -84.0, -102.0, -122.0, -142.0, -160.0, -175.0, 175.0, 160.0, 142.0,
                122.0, 102.0, 84.0, 68.0, 54.0,
            ];
            for &deg in &side_degs {
                let th = deg.to_radians();
                let side = if deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let root = eliza_ring_point(cranium_center, y_off, 1.664, th, 0.0025);
                let mid = eliza_ring_point(cranium_center, y_off, 1.628, th, 0.0035);
                let tip = eliza_ring_point(
                    cranium_center,
                    y_off,
                    if th.cos() < -0.2 { 1.568 } else { 1.608 },
                    th,
                    0.0025,
                );
                tubes.push(HairGuideTube {
                    control_points: vec![root, mid, tip],
                    radii: vec![0.014, 0.014, 0.010],
                    strand_count: 22,
                    curl_turns: 0.15,
                    curl_amp: 0.0008,
                });
                side_signs.push(side);
            }
            (tubes, side_signs, 0.011, 0.007, 9191)
        }
    }
}

fn project_eliza_hair_collider(
    mut p: Vec3,
    cranium_center: Vec3,
    y_base_offset: f32,
    side_sign: f32,
    radial_pad: f32,
    style: ElizaHairStyle,
) -> Vec3 {
    let y_un = p.y - y_base_offset;
    let dz = p.z - cranium_center.z;

    // 1. Exact measured elliptical skull shell push-out (`+2..4 mm` outside real skull).
    if y_un > 1.545 && y_un <= 1.724 {
        let (rx_raw, rz_f_raw, rz_b_raw) = eliza_skull_radii(y_un);
        let rx = rx_raw + radial_pad;
        let rz = (if dz >= 0.0 { rz_f_raw } else { rz_b_raw }) + radial_pad;
        let nx = p.x / rx.max(1e-4);
        let nz = dz / rz.max(1e-4);
        let d2 = nx * nx + nz * nz;
        if d2 < 1.0 && d2 > 1e-6 {
            let inv = 1.0 / d2.sqrt();
            p.x *= inv;
            p.z = cranium_center.z + dz * inv;
        } else if y_un > 1.716 && d2 <= 1e-6 {
            p.y = 1.722 + radial_pad + y_base_offset;
        }
    }

    // 2. Neck cylinder clearance (no harsh brow/chest step-clamps; guide tubes already curve
    //    smoothly around the brows, temples, and clavicles!).
    if y_un < 1.555 && y_un > 1.39 {
        let dx = p.x;
        let ndz = p.z - 0.008;
        let r_neck = 0.058 + radial_pad * 0.5;
        let d = (dx * dx + ndz * ndz).sqrt();
        if d < r_neck {
            let nx = if d > 1e-5 { dx / d } else { side_sign };
            let nz = if d > 1e-5 { ndz / d } else { -0.4 };
            p.x = nx * r_neck;
            p.z = 0.008 + nz * r_neck;
        }
    }

    // 3. Soft shoulder height limit for short cuts only (AuburnWaves flows smoothly down chest).
    if style != ElizaHairStyle::AuburnWaves
        && y_un < 1.448
        && p.x.abs() < 0.165
        && p.z > -0.095
        && p.z < 0.085
    {
        p.y = p.y.max(1.448 + y_base_offset);
    }

    p
}

fn render_lee_perry_smith_male_proof(
    gpu: &WgpuRenderDevice,
    repo_root: &Path,
    out_dir: &Path,
    tex_atlas: &HairCardTextureAtlas,
) -> Result<(), Box<dyn Error>> {
    let asset_dir = repo_root.join("port_mounts/fernbank/persona");
    let glb_path = asset_dir.join("LeePerrySmith.glb");
    let albedo_path = asset_dir.join("Map-COL.jpg");
    let normal_path = asset_dir.join("Normal.jpg");
    if !glb_path.exists() {
        println!("Skipping Proof 3: {} not found", glb_path.display());
        return Ok(());
    }

    let raw_head = load_head_mesh(&glb_path)?;
    let albedo_img = image::open(&albedo_path)?.to_rgba8();
    let normal_img = image::open(&normal_path)?.to_rgba8();

    let (radii, thicknesses) = build_anatomical_skin_optics(&raw_head.positions);
    let skin_verts = pack_skin_optics_vertices(&radii, &thicknesses);

    // Normalize `LeePerrySmith.glb` (`y ≈ -3.97..3.97`) to human SI meters (`~46cm` shoulders,
    // crown `y = 1.74m`) so `FueShinglingPlant` and GPU FTL-XPBD run in physical meters.
    let scale = 0.054_f32;
    let offset = Vec3::new(0.09 * scale, 1.74 - 3.9725 * scale, 0.0);
    let scaled_positions: Vec<Vec3> = raw_head
        .positions
        .iter()
        .map(|&p| p * scale + offset)
        .collect();

    let male_pheno = AnatomicalPhenotypeParams {
        age_years: 58.0,
        sex_spectrum: 0.92,
        muscle_mass: 0.56,
        body_fat: 0.30,
        bone_frame_robustness: 0.72,
        shoulder_to_hip_ratio: 1.48,
        ..Default::default()
    };
    let male_base_meas = BodyMeasurements {
        height_cm: 181.0,
        shoulder_width_cm: 47.0,
        ..Default::default()
    };
    let male_base_skin = SkinComplexionParams {
        melanin: 0.32,
        hemoglobin_flush: 0.28,
        scatter_radius_mm: 1.25,
        pore_scale: 1.35,
        oil_sheen: 0.14,
        sweat_amount: 0.02,
        freckle_density: 0.12,
        ..Default::default()
    };
    let (male_body, male_skin) = SomaUnifiedBodyAdapter::synthesize_body_and_skin(
        &male_pheno,
        &male_base_meas,
        &male_base_skin,
    );

    let (strands, atlas, telemetry) = build_lee_scalp_hair_and_bake(
        gpu,
        &raw_head.positions,
        &scaled_positions,
        &raw_head.normals,
        &raw_head.indices,
        scale,
        offset,
    )?;
    println!(
        "Proof 3 (silver male) age=58 shoulder={:.1}cm skin(mel={:.2}, pore={:.2}, oil={:.2}) hair: follicles={} -> strands={} -> xpbd_steps={} (max_disp={:.4}m) -> locks={} -> quads={}",
        male_body.measurements.shoulder_width_cm,
        male_skin.melanin,
        male_skin.pore_scale,
        male_skin.oil_sheen,
        telemetry.follicle_count,
        strands.len(),
        telemetry.xpbd_steps,
        telemetry.max_xpbd_displacement_m,
        telemetry.lock_count,
        atlas.quads.len(),
    );

    let dispatch = PersonaGpuFrameDispatch::from_persona(
        &male_skin,
        PersonaLodTier::HeroLod0,
        &skin_verts,
        &atlas.quads,
    )
    .with_hair_atlas_grid(atlas.atlas_cols, atlas.atlas_rows)
    .with_hair_texture_atlas(
        tex_atlas.rgba_data.clone(),
        tex_atlas.width,
        tex_atlas.height,
    )
    .with_hair_appearance([0.72, 0.72, 0.74], 0.18, 0.05);

    let male_submesh = PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &scaled_positions,
            normals: &raw_head.normals,
            uvs: &raw_head.uvs,
            indices: &raw_head.indices,
            albedo_rgba: Some((albedo_img.as_raw(), albedo_img.width(), albedo_img.height())),
            normal_rgba: Some((normal_img.as_raw(), normal_img.width(), normal_img.height())),
            srmf_rgba: None,
            authored_skin: None,
        },
        base_color_tint: [1.0, 1.0, 1.0, 1.0],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    };

    let rgba = gpu.render_persona_character_offscreen_rgba(
        &dispatch,
        &[male_submesh],
        PORTRAIT_SIZE,
        PORTRAIT_SIZE,
    )?;
    let path = out_dir.join("persona_proof_3_silver_male.png");
    image::save_buffer(
        &path,
        &rgba,
        PORTRAIT_SIZE,
        PORTRAIT_SIZE,
        image::ColorType::Rgba8,
    )?;
    println!(
        "Saved {} ({}x{}, {} verts, {} hair quads, {} bytes on disk)",
        path.display(),
        PORTRAIT_SIZE,
        PORTRAIT_SIZE,
        scaled_positions.len(),
        atlas.quads.len(),
        std::fs::metadata(&path)?.len()
    );
    Ok(())
}

fn build_lee_scalp_hair_and_bake(
    gpu: &WgpuRenderDevice,
    raw_positions: &[Vec3],
    scaled_positions: &[Vec3],
    normals: &[Vec3],
    indices: &[u32],
    scale: f32,
    offset: Vec3,
) -> Result<(Vec<HairStrand>, HairCardAtlas, PersonaHairTelemetry), Box<dyn Error>> {
    // Cranium bounds measured directly from `LeePerrySmith.glb` raw coordinates:
    //   crown top y≈3.97, nose tip y≈1.10 z≈2.59, eyes y≈1.5..2.0, ears |x+0.09|>1.48 y∈(0.69,2.75).
    let raw_cranium_center = Vec3::new(-0.09, 1.85, 0.08);
    let cranium_center = raw_cranium_center * scale + offset;
    let silver_tint = Vec3::new(0.72, 0.72, 0.74);

    let accept_scalp = |raw_p: Vec3, n: Vec3| -> bool {
        if (raw_p - raw_cranium_center).dot(n) <= 0.0 {
            return false;
        }
        let ax = (raw_p.x + 0.09).abs();
        let side_t = (ax / 1.48).clamp(0.0, 1.0);
        // Classic mature male hairline: clear forehead & brows, subtle temple sweep, full nape.
        let min_y = if raw_p.z < -0.35 {
            0.78
        } else if raw_p.z <= 0.90 {
            2.12 - 0.16 * side_t
        } else {
            let ft = ((raw_p.z - 0.90) / 1.15).clamp(0.0, 1.0);
            let hairline_y = 2.86 - 0.24 * side_t.powf(1.4);
            2.12 + ft * (hairline_y - 2.12)
        };
        if raw_p.y < min_y || ax > 1.72 {
            return false;
        }
        // Exclude outer ears.
        if ax > 1.44 && raw_p.y < 2.78 && raw_p.z > -0.85 && raw_p.z < 0.42 {
            return false;
        }
        true
    };

    // Sample vertices + triangle centroids/midpoints since LeePerrySmith's crown mesh is sparser.
    let mut cell_map: HashMap<(i32, i32, i32), (Vec3, Vec3)> = HashMap::new();
    let cell_size = 0.0085_f32;
    let mut insert_candidate = |raw_p: Vec3, scaled_p: Vec3, raw_n: Vec3| {
        let n = raw_n.normalize_or(Vec3::Y);
        if !accept_scalp(raw_p, n) {
            return;
        }
        let key = (
            (scaled_p.x / cell_size).floor() as i32,
            (scaled_p.y / cell_size).floor() as i32,
            (scaled_p.z / cell_size).floor() as i32,
        );
        cell_map
            .entry(key)
            .and_modify(|entry| {
                if scaled_p.y > entry.0.y {
                    *entry = (scaled_p, n);
                }
            })
            .or_insert((scaled_p, n));
    };

    for ((&rp, &sp), &n) in raw_positions
        .iter()
        .zip(scaled_positions.iter())
        .zip(normals.iter())
    {
        insert_candidate(rp, sp, n);
    }
    for tri in indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (r0, r1, r2) = (raw_positions[i0], raw_positions[i1], raw_positions[i2]);
        let (s0, s1, s2) = (
            scaled_positions[i0],
            scaled_positions[i1],
            scaled_positions[i2],
        );
        let (n0, n1, n2) = (normals[i0], normals[i1], normals[i2]);
        let samples = [
            ((r0 + r1 + r2) / 3.0, (s0 + s1 + s2) / 3.0, n0 + n1 + n2),
            ((r0 + r1) * 0.5, (s0 + s1) * 0.5, n0 + n1),
            ((r1 + r2) * 0.5, (s1 + s2) * 0.5, n1 + n2),
            ((r2 + r0) * 0.5, (s2 + s0) * 0.5, n2 + n0),
        ];
        for (rp, sp, rn) in samples {
            insert_candidate(rp, sp, rn);
        }
    }

    let mut follicles: Vec<(Vec3, Vec3)> = cell_map.into_values().collect();
    if follicles.is_empty() {
        return Err("scalp mask yielded zero follicles on LeePerrySmith head mesh".into());
    }
    follicles.sort_by(|a, b| {
        let ang_a = a.0.x.atan2(a.0.z - cranium_center.z);
        let ang_b = b.0.x.atan2(b.0.z - cranium_center.z);
        ang_a
            .partial_cmp(&ang_b)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.0.y
                    .partial_cmp(&b.0.y)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    // Swept-back silver-gray masculine hairstyle with gentle side part at `x = -0.024`.
    let part_x = -0.024_f32;
    let mut guides: Vec<HairStrand> = Vec::with_capacity(follicles.len());
    let mut attrs: Vec<HairCurveXpbdAttrs> = Vec::with_capacity(follicles.len());
    for (idx, &(pos, normal)) in follicles.iter().enumerate() {
        let dx_part = pos.x - part_x;
        let side_sign = if dx_part >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let front_factor = ((pos.z - cranium_center.z) / 0.095).clamp(0.0, 1.0);
        let crown_factor = ((pos.y - (cranium_center.y + 0.045)) / 0.070).clamp(0.0, 1.0);

        let flow_dir = Vec3::new(
            side_sign * (0.30 + 0.25 * (1.0 - crown_factor)),
            0.22 * front_factor + 0.08 * crown_factor - 0.56 * (1.0 - front_factor),
            -0.88 - 0.22 * front_factor,
        )
        .normalize_or(Vec3::new(side_sign * 0.22, -0.32, -0.92));

        let strand_len = 0.056 + 0.046 * crown_factor + 0.024 * front_factor;
        let base_width = 0.0115 + 0.003 * (1.0 - front_factor);

        let planter = FueShinglingPlant {
            emergence_angle_rad: 14.0_f32.to_radians(),
            shingle_direction: flow_dir,
            root_embed_depth_m: 0.0,
            strand_length_m: strand_len,
            gravity_droop: 0.42,
            jitter_radians: 0.05,
            segment_count: 7,
            base_width,
        };
        let mut strand = planter.plant_follicle(
            pos + normal * 0.0015,
            normal,
            Some(flow_dir),
            idx as u64 ^ 0x5117_E258,
            silver_tint,
        );
        let segs = strand.control_points.len();
        let step_len = strand_len / segs.max(1) as f32;
        let mut cur = strand.root_pos;
        let mut tangent = planter.compute_emergent_direction(normal, Some(flow_dir), idx as u64);
        let mut widths = Vec::with_capacity(segs + 1);
        widths.push(base_width * 0.90);
        for k in 0..segs {
            let u = (k + 1) as f32 / segs.max(1) as f32;
            let radial = (cur - cranium_center).normalize_or(normal);
            let sweep = Vec3::new(
                side_sign * 0.22 * (1.0 - 0.5 * u),
                0.18 * (1.0 - u) * front_factor - 0.52 * u,
                -0.88 + 0.28 * u * (1.0 - front_factor),
            )
            .normalize_or(Vec3::NEG_Z);
            let glide = (sweep - radial * sweep.dot(radial)).normalize_or(sweep);
            tangent = tangent.lerp(glide, 0.72).normalize_or(Vec3::NEG_Z);
            cur += tangent * step_len;
            let pad =
                0.002 + 0.008 * (u * std::f32::consts::PI).sin() * (0.45 + 0.55 * crown_factor);
            cur = project_lee_head_collider(cur, cranium_center, side_sign, pad);
            strand.control_points[k] = cur;
            widths.push(base_width * (1.0 - 0.52 * u * u));
        }
        strand.widths = widths;
        guides.push(strand);
        attrs.push(HairCurveXpbdAttrs {
            tie_group: 0,
            tail_u: 0.0,
            structure_id: 0,
            surface_hold: 0.68 + 0.16 * crown_factor,
        });
    }

    let mut graph = GroomNodeGraph::new();
    graph.push_node(
        "Male Scalp Scatter",
        GroomModifierKind::Scatter {
            count: 36,
            radius: 0.006,
            seed: 5858,
        },
    );
    graph.push_node(
        "Sweep Interpolate",
        GroomModifierKind::Interpolate {
            subdivisions_per_pair: 1,
            preserve_guides: true,
        },
    );
    graph.push_node_with_blend(
        "Swept Clump",
        0.54,
        GroomModifierKind::MultiLevelClump {
            levels: 2,
            clump_strength: 0.36,
            tip_tightness: 0.60,
        },
    );
    graph.push_node_with_blend(
        "Natural Wave",
        0.34,
        GroomModifierKind::Curl {
            amplitude: 0.0024,
            frequency: 1.55,
            phase: 0.25,
        },
    );
    graph.push_node(
        "Silver Hair Aging",
        GroomModifierKind::HairAgingMelanin {
            age_factor: 0.85,
            gray_ratio: 0.82,
        },
    );

    let (mut all_strands, all_attrs) = graph.evaluate_with_xpbd_attrs(&guides, &attrs);
    for s in &mut all_strands {
        let side_sign = if s.root_pos.x >= part_x { 1.0 } else { -1.0 };
        let segs = s.control_points.len();
        for (k, cp) in s.control_points.iter_mut().enumerate() {
            let u = (k + 1) as f32 / segs.max(1) as f32;
            let pad = 0.002 + 0.007 * (u * std::f32::consts::PI).sin();
            *cp = project_lee_head_collider(*cp, cranium_center, side_sign, pad);
        }
    }

    let voxel_grid = HairVolumeVoxelGrid::from_strands(&all_strands, [8, 8, 8], 0.04, 1.5, 10.0);
    let mut xpbd_steps = 0_u32;
    let mut max_disp = 0.0_f32;
    if let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) {
        let hair_sim = PersonaHairGpuPipeline::new(device, wgpu::TextureFormat::Rgba16Float)?;
        let mut upload =
            PersonaHairGpuPipeline::pack_xpbd_upload(&all_strands, &all_attrs, &voxel_grid);
        let initial_pos: Vec<Vec3> = upload
            .particles
            .iter()
            .map(|p| Vec3::new(p.pos_inv_mass[0], p.pos_inv_mass[1], p.pos_inv_mass[2]))
            .collect();
        let sim_uniforms = HairXpbdSimUniformsGpu {
            dt_substep_gravity_damping: [1.0 / 60.0, 4.0, -9.81, 0.86],
            wind_and_stiffness: [0.004, 0.0, -0.025, 0.42],
            voxel_bounds_min_pressure: [
                voxel_grid.bounds_min.x,
                voxel_grid.bounds_min.y,
                voxel_grid.bounds_min.z,
                0.04,
            ],
            voxel_bounds_max_hold: [
                voxel_grid.bounds_max.x,
                voxel_grid.bounds_max.y,
                voxel_grid.bounds_max.z,
                0.82,
            ],
            voxel_dims_and_counts: [
                voxel_grid.dims[0],
                voxel_grid.dims[1],
                voxel_grid.dims[2],
                upload.strand_count,
            ],
            collider_sphere: [cranium_center.x, cranium_center.y, cranium_center.z, 0.110],
            tie_anchor_pos_stiffness: [0.0, 1.66, -0.10, 0.0],
        };
        for _ in 0..6_u32 {
            hair_sim.dispatch_ftl_xpbd_step(device, queue, &sim_uniforms, &mut upload)?;
            xpbd_steps += 1;
        }
        for (s_idx, strand) in all_strands.iter_mut().enumerate() {
            let meta = upload.strand_meta[s_idx];
            let first = meta.first_particle as usize;
            let count = meta.point_count as usize;
            let side_sign = if strand.root_pos.x >= part_x {
                1.0
            } else {
                -1.0
            };
            for local_i in 1..count {
                let p_idx = first + local_i;
                let u = local_i as f32 / (count - 1).max(1) as f32;
                let pad = 0.002 + 0.007 * (u * std::f32::consts::PI).sin();
                if let (Some(part), Some(cp)) = (
                    upload.particles.get(p_idx),
                    strand.control_points.get_mut(local_i - 1),
                ) {
                    let settled = Vec3::new(
                        part.pos_inv_mass[0],
                        part.pos_inv_mass[1],
                        part.pos_inv_mass[2],
                    );
                    if settled.is_finite() {
                        max_disp = max_disp.max(settled.distance(initial_pos[p_idx]));
                        *cp = project_lee_head_collider(settled, cranium_center, side_sign, pad);
                    }
                }
            }
        }
    }

    let stride = (all_strands.len() / 900).max(1);
    let clusters: Vec<HairLockCluster> = all_strands
        .iter()
        .enumerate()
        .step_by(stride)
        .enumerate()
        .map(|(lock_idx, (strand_idx, _))| HairLockCluster {
            id: lock_idx as u32,
            guide_index: strand_idx,
            strand_indices: vec![strand_idx],
            clump_factor: 0.05,
            curl_amplitude: 0.002,
        })
        .collect();
    let atlas = StrandToCardBaker::bake_cards(&all_strands, &clusters, 4, 4);
    Ok((
        all_strands,
        atlas,
        PersonaHairTelemetry {
            tube_count: 0,
            follicle_count: follicles.len(),
            xpbd_steps,
            max_xpbd_displacement_m: max_disp,
            lock_count: clusters.len(),
        },
    ))
}

fn project_lee_head_collider(
    mut p: Vec3,
    cranium_center: Vec3,
    side_sign: f32,
    radial_pad: f32,
) -> Vec3 {
    let r = Vec3::new(0.089 + radial_pad, 0.114 + radial_pad, 0.110 + radial_pad);
    let rel = (p - cranium_center) / r;
    let len = rel.length();
    if len < 1.0 && len > 1e-5 {
        p = cranium_center + (rel / len) * r;
    }
    // Keep forehead/eyes/nose open while allowing hair to crown above the hairline.
    if p.z > cranium_center.z + 0.045 && p.y < cranium_center.y + 0.052 {
        let target_x = side_sign * (0.088 + radial_pad);
        p.x += (target_x - p.x) * 0.72;
        p.z = p.z.min(cranium_center.z + 0.045);
    }
    p
}

fn build_groomed_hair_atlas() -> (Vec<HairStrand>, HairCardAtlas) {
    let guide_count = 12_usize;
    let center = (guide_count as f32 - 1.0) * 0.5;
    let base_guides: Vec<HairStrand> = (0..guide_count)
        .map(|i| {
            let offset = (i as f32 - center) * 0.016;
            HairStrand {
                root_pos: Vec3::new(offset, 1.72, 0.0),
                root_normal: Vec3::Y,
                control_points: vec![
                    Vec3::new(offset * 0.9, 1.70, -0.04),
                    Vec3::new(offset * 0.75, 1.65, -0.08),
                    Vec3::new(offset * 0.65, 1.57, -0.11),
                    Vec3::new(offset * 0.85, 1.47, -0.12),
                ],
                widths: vec![0.008, 0.007, 0.006, 0.005, 0.003],
                tint: Vec3::new(0.24, 0.14, 0.08),
            }
        })
        .collect();

    let mut graph = GroomNodeGraph::new();
    graph.push_node(
        "Crown Scatter",
        GroomModifierKind::Scatter {
            count: 24,
            radius: 0.018,
            seed: 42,
        },
    );
    graph.push_node_with_blend(
        "Lock Clump",
        0.75,
        GroomModifierKind::MultiLevelClump {
            levels: 2,
            clump_strength: 0.45,
            tip_tightness: 0.65,
        },
    );
    graph.push_node_with_blend(
        "Wave Curl",
        0.55,
        GroomModifierKind::Curl {
            amplitude: 0.008,
            frequency: 3.2,
            phase: 0.4,
        },
    );

    let groomed = graph.evaluate(&base_guides);
    let clusters: Vec<HairLockCluster> = (0..guide_count)
        .map(|g| {
            let child_a = guide_count + g * 2;
            let child_b = child_a + 1;
            HairLockCluster {
                id: g as u32,
                guide_index: g,
                strand_indices: vec![child_a, child_b],
                clump_factor: 0.45,
                curl_amplitude: 0.008,
            }
        })
        .collect();

    let atlas = StrandToCardBaker::bake_cards(&groomed, &clusters, 4, 4);
    (groomed, atlas)
}

#[allow(clippy::too_many_arguments)]
fn render_persona_studio_ui_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    panel: &mut PersonaStudioPanel,
    portrait_rgba: &[u8],
    phys: &PhysiologicalSkinState,
    skin: &SkinComplexionParams,
    groomed_strand_count: usize,
    hair_atlas: &HairCardAtlas,
    stats: &PortraitStats,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let ctx = egui::Context::default();
    apply_studio_obsidian_theme(&ctx);

    let portrait_img = egui::ColorImage::from_rgba_unmultiplied(
        [stats.render_size.0 as usize, stats.render_size.1 as usize],
        portrait_rgba,
    );
    let portrait_tex = ctx.load_texture(
        "persona_portrait_preview",
        portrait_img,
        egui::TextureOptions::LINEAR,
    );

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = egui_wgpu::Renderer::new(device, format, Default::default());
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: 1.0,
    };
    let screen_rect =
        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width as f32, height as f32));

    let mut shapes = Vec::new();
    for step in 0..4 {
        let input = egui::RawInput {
            screen_rect: Some(screen_rect),
            time: Some(step as f64 / 60.0),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            draw_snapshot_layout(
                ui,
                panel,
                &portrait_tex,
                phys,
                skin,
                groomed_strand_count,
                hair_atlas,
                stats,
            );
        });
        for (id, deltas) in out.textures_delta.set.drain() {
            for delta in deltas {
                renderer.update_texture(device, queue, id, &delta);
            }
        }
        out.textures_delta.clear();
        shapes = out.shapes;
    }

    let jobs = ctx.tessellate(shapes, screen.pixels_per_point);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("persona_studio_ui_capture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("persona_studio_ui_encoder"),
    });
    let extra = renderer.update_buffers(device, queue, &mut encoder, &jobs, &screen);
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("persona_studio_ui_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.create_view(&Default::default()),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.051,
                        g: 0.059,
                        b: 0.078,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
    }

    let row_bytes = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("persona_studio_ui_readback"),
        size: u64::from(height) * u64::from(row_bytes),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(height),
            },
        },
        target.size(),
    );
    queue.submit(extra.into_iter().chain([encoder.finish()]));

    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    })?;
    receiver.recv()??;

    let rgba: Vec<u8> = slice
        .get_mapped_range()?
        .chunks_exact(row_bytes as usize)
        .flat_map(|row| row[..width as usize * 4].iter().copied())
        .collect();
    readback.unmap();

    Ok(rgba)
}

#[allow(clippy::too_many_arguments)]
fn draw_snapshot_layout(
    ui: &mut egui::Ui,
    panel: &mut PersonaStudioPanel,
    portrait_tex: &egui::TextureHandle,
    phys: &PhysiologicalSkinState,
    skin: &SkinComplexionParams,
    groomed_strand_count: usize,
    hair_atlas: &HairCardAtlas,
    stats: &PortraitStats,
) {
    egui::Panel::top("persona_snapshot_header")
        .exact_size(46.0)
        .frame(
            egui::Frame::new()
                .fill(STUDIO_OBSIDIAN_PANEL)
                .inner_margin(Margin::symmetric(18, 10))
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER)),
        )
        .show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    RichText::new("Foreplay Persona Studio")
                        .size(16.0)
                        .strong()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                ui.separator();
                ui.label(
                    RichText::new("Studio Obsidian Pro")
                        .size(12.0)
                        .color(CHROMA_CYAN_2D),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "HeroLod0 · {}×{} · {} GPU passes · ACES",
                            stats.render_size.0, stats.render_size.1, stats.gpu_passes
                        ))
                        .monospace()
                        .size(12.0)
                        .color(CHROMA_MINT_UI),
                    );
                });
            });
        });

    egui::Panel::left("persona_controls_panel")
        .exact_size(612.0)
        .resizable(false)
        .frame(
            egui::Frame::new()
                .fill(STUDIO_OBSIDIAN_CANVAS)
                .inner_margin(Margin::symmetric(16, 12)),
        )
        .show(ui, |ui| {
            egui::Frame::new()
                .fill(STUDIO_OBSIDIAN_CARD)
                .corner_radius(CornerRadius::same(8))
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    panel.draw(ui);
                });

            ui.add_space(10.0);

            egui::Frame::new()
                .fill(STUDIO_OBSIDIAN_CARD)
                .corner_radius(CornerRadius::same(8))
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .inner_margin(Margin::symmetric(14, 12))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("Physiology, Groom & Real Mesh Telemetry")
                            .strong()
                            .color(CHROMA_MAGENTA_AI),
                    );
                    ui.add_space(6.0);
                    egui::Grid::new("persona_telemetry_grid")
                        .num_columns(4)
                        .spacing([12.0, 5.0])
                        .show(ui, |ui| {
                            telemetry_pair(
                                ui,
                                "Mesh",
                                &format!(
                                    "{} sub · {} v · {} t",
                                    stats.submesh_count, stats.vertex_count, stats.triangle_count
                                ),
                                "Optics",
                                &format!("{} B (2B/v)", stats.skin_optics_bytes),
                            );
                            telemetry_pair(
                                ui,
                                "Heart/Flush",
                                &format!(
                                    "{:.0} BPM / {:.2}",
                                    phys.heart_rate_bpm, skin.hemoglobin_flush
                                ),
                                "Tex (A/N)",
                                &format!(
                                    "{}×{} / {}×{}",
                                    stats.albedo_size.0,
                                    stats.albedo_size.1,
                                    stats.normal_size.0,
                                    stats.normal_size.1
                                ),
                            );
                            telemetry_pair(
                                ui,
                                "Melanin",
                                &format!(
                                    "{:.2} (SSS {:.1}mm)",
                                    skin.melanin, skin.scatter_radius_mm
                                ),
                                "Groom",
                                &format!(
                                    "{groomed_strand_count}->{}q ({}×{})",
                                    hair_atlas.quads.len(),
                                    hair_atlas.atlas_cols,
                                    hair_atlas.atlas_rows
                                ),
                            );
                        });
                });
        });

    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(STUDIO_OBSIDIAN_CANVAS)
                .inner_margin(Margin::symmetric(16, 12)),
        )
        .show(ui, |ui| {
            egui::Frame::new()
                .fill(STUDIO_OBSIDIAN_CARD)
                .corner_radius(CornerRadius::same(8))
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Live 3D Persona Viewport")
                                .strong()
                                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new("3-Point Studio · Separable SSS · ACES")
                                    .small()
                                    .color(CHROMA_CYAN_2D),
                            );
                        });
                    });
                    ui.add_space(10.0);

                    let avail = ui.available_size();
                    let aspect =
                        (stats.render_size.0 as f32 / stats.render_size.1.max(1) as f32).max(0.1);
                    let max_h = (avail.y - 34.0).max(200.0);
                    let max_w = avail.x.max(200.0);
                    let (disp_w, disp_h) = if max_w / max_h > aspect {
                        (max_h * aspect, max_h)
                    } else {
                        (max_w, max_w / aspect)
                    };
                    ui.vertical_centered(|ui| {
                        ui.allocate_ui(egui::vec2(disp_w, disp_h), |ui| {
                            egui::Frame::new()
                                .fill(Color32::from_rgb(0x09, 0x0b, 0x10))
                                .corner_radius(CornerRadius::same(6))
                                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                                .show(ui, |ui| {
                                    ui.add(egui::Image::new((
                                        portrait_tex.id(),
                                        egui::vec2(disp_w, disp_h),
                                    )));
                                });
                        });
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(&stats.caption)
                                .small()
                                .monospace()
                                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                        );
                    });
                });
        });
}

fn telemetry_pair(ui: &mut egui::Ui, label_a: &str, value_a: &str, label_b: &str, value_b: &str) {
    ui.label(
        RichText::new(label_a)
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
    );
    ui.label(
        RichText::new(value_a)
            .small()
            .monospace()
            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
    );
    ui.label(
        RichText::new(label_b)
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
    );
    ui.label(
        RichText::new(value_b)
            .small()
            .monospace()
            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
    );
    ui.end_row();
}
