// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! GPU bridge rendering [`foreplay_people::Person`] meshes (with optional
//! [`VoluntaryFlex`] poses and [`BakedSurfaceMaps`]) directly through the
//! `persona_gpu` PBR/SSS Metal/Vulkan pipeline.

use std::collections::HashMap;

use bevy_math::{Vec2, Vec3};
use foreplay_people::{
    Person, VoluntaryFlex,
    basis::Basis,
    scan_bake::{BakedSurfaceMaps, linear_to_srgb},
};
use foreplay_persona::{PersonaLodTier, SkinComplexionParams};

use crate::{
    WgpuRenderDevice,
    persona_gpu::{
        PersonaCameraOverride, PersonaGpuFrameDispatch, PersonaMeshInput,
        PersonaStudioLightingOverride,
    },
    persona_portrait::PortraitLookdevPreset,
};

/// Neutral SRMF fallback matching `persona_gpu.rs` (`[128, 150, 255, 128]`).
const NEUTRAL_SRMF_RGBA: [u8; 4] = [128, 150, 255, 128];

/// Options controlling [`render_person_surface_maps_rgba`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonGpuRenderOptions {
    pub width: u32,
    pub height: u32,
    pub camera: PersonaCameraOverride,
    pub lookdev: PortraitLookdevPreset,
    pub lighting_override: Option<PersonaStudioLightingOverride>,
    pub complexion: SkinComplexionParams,
    /// Scalar multiplier applied to `baked.disp_mm_i16` (`1.0` = physical metres).
    pub disp_scale: f32,
}

impl Default for PersonGpuRenderOptions {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            camera: PersonaCameraOverride::default(),
            lookdev: PortraitLookdevPreset::StudioNeutral,
            lighting_override: None,
            complexion: SkinComplexionParams::default(),
            disp_scale: 1.0,
        }
    }
}

fn compute_welded_normals(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for tri in tris {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(&p0), Some(&p1), Some(&p2)) =
            (positions.get(i0), positions.get(i1), positions.get(i2))
        else {
            continue;
        };
        let a = Vec3::from_array(p0);
        let b = Vec3::from_array(p1);
        let c = Vec3::from_array(p2);
        let f = (b - a).cross(c - a);
        if f.is_finite() {
            acc[i0] += f;
            acc[i1] += f;
            acc[i2] += f;
        }
    }
    for n in &mut acc {
        *n = n.normalize_or(Vec3::Z);
    }
    acc
}

fn sample_disp_i16_bilinear(disp: &[i16], size: usize, u: f32, v: f32) -> f32 {
    if size == 0 {
        return 0.0;
    }
    let Some(total) = size.checked_mul(size) else {
        return 0.0;
    };
    if disp.len() < total {
        return 0.0;
    }
    let w = size as i32;
    let u_s = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let v_s = if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fx = u_s * w as f32 - 0.5;
    let fy = v_s * w as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let cx0 = x0.clamp(0, w - 1) as usize;
    let cy0 = y0.clamp(0, w - 1) as usize;
    let cx1 = (x0 + 1).clamp(0, w - 1) as usize;
    let cy1 = (y0 + 1).clamp(0, w - 1) as usize;
    let d00 = disp[cy0 * size + cx0] as f32;
    let d10 = disp[cy0 * size + cx1] as f32;
    let d01 = disp[cy1 * size + cx0] as f32;
    let d11 = disp[cy1 * size + cx1] as f32;
    let top = d00 + (d10 - d00) * tx;
    let bot = d01 + (d11 - d01) * tx;
    top + (bot - top) * ty
}

fn linear_rgb_to_srgb_rgba8(rgb: [f32; 3]) -> [u8; 4] {
    let ch = |c: f32| -> u8 {
        let safe = if c.is_finite() { c } else { 0.0 };
        (linear_to_srgb(safe).clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [ch(rgb[0]), ch(rgb[1]), ch(rgb[2]), 255]
}

/// Builds seam-split GPU-ready `(positions, normals, uvs, indices)` for a
/// [`Person`], matching [`Basis::builtin`] UVs and `uv_triangles`.
///
/// When `baked` is provided and `disp_scale` is non-zero, `baked.disp_mm_i16`
/// is sampled bilinearly per UV corner, averaged per welded vertex so UV seams
/// never tear, applied as `i16 as f32 * 1e-5 * disp_scale` along smooth welded
/// vertex normals, and smooth vertex normals are recomputed afterwards.
#[must_use]
pub fn build_person_render_positions(
    person: &Person,
    flex: Option<&VoluntaryFlex>,
    baked: Option<&BakedSurfaceMaps>,
    disp_scale: f32,
) -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec2>, Vec<u32>) {
    let basis = Basis::builtin();
    let mut welded = match flex {
        Some(f) => person.flexed_rest_positions(f),
        None => person.body.rest_positions.clone(),
    };

    // Build deduplicated seam-split corners matching `Basis::builtin().uvs` & `uv_triangles`.
    let mut corner_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut seam_source: Vec<u32> = Vec::with_capacity(basis.base.len());
    let mut uvs: Vec<Vec2> = Vec::with_capacity(basis.base.len());
    let mut indices: Vec<u32> = Vec::with_capacity(basis.triangles.len() * 3);
    for (tri, uv_tri) in basis.triangles.iter().zip(&basis.uv_triangles) {
        for k in 0..3 {
            let p_idx = tri[k];
            let uv_idx = uv_tri[k];
            let next_id = seam_source.len() as u32;
            let id = *corner_map.entry((p_idx, uv_idx)).or_insert_with(|| {
                seam_source.push(p_idx);
                let uv = basis.uvs.get(uv_idx as usize).copied().unwrap_or([0.0, 0.0]);
                uvs.push(Vec2::from_array(uv));
                next_id
            });
            indices.push(id);
        }
    }

    let safe_disp_scale = if disp_scale.is_finite() {
        disp_scale
    } else {
        0.0
    };
    if let Some(maps) = baked
        && safe_disp_scale != 0.0
        && maps.size > 0
        && (maps.size as usize)
            .checked_mul(maps.size as usize)
            .is_some_and(|total| maps.disp_mm_i16.len() >= total)
    {
        let base_normals = compute_welded_normals(&welded, &basis.triangles);
        let size = maps.size as usize;
        let mut disp_sum = vec![0.0_f32; welded.len()];
        let mut disp_cnt = vec![0_u32; welded.len()];
        for (&src, &uv) in seam_source.iter().zip(&uvs) {
            let si = src as usize;
            if si < welded.len() {
                disp_sum[si] += sample_disp_i16_bilinear(&maps.disp_mm_i16, size, uv.x, uv.y);
                disp_cnt[si] += 1;
            }
        }
        for i in 0..welded.len() {
            if disp_cnt[i] > 0 {
                let avg_i16 = disp_sum[i] / disp_cnt[i] as f32;
                let delta_m = avg_i16 * 1e-5 * safe_disp_scale;
                if delta_m.is_finite() {
                    let n = base_normals[i];
                    welded[i][0] += n.x * delta_m;
                    welded[i][1] += n.y * delta_m;
                    welded[i][2] += n.z * delta_m;
                }
            }
        }
    }

    let welded_normals = compute_welded_normals(&welded, &basis.triangles);
    let mut positions = Vec::with_capacity(seam_source.len());
    let mut normals = Vec::with_capacity(seam_source.len());
    for &src in &seam_source {
        let si = src as usize;
        let p = welded.get(si).copied().unwrap_or([0.0; 3]);
        let n = welded_normals.get(si).copied().unwrap_or(Vec3::Z);
        positions.push(Vec3::from_array(p));
        normals.push(n);
    }

    (positions, normals, uvs, indices)
}

/// Renders a [`Person`] (with optional [`VoluntaryFlex`] and baked scan maps)
/// through [`WgpuRenderDevice::render_persona_mesh_with_camera_and_lighting_rgba`].
///
/// When `baked` is `None`, uploads a 1x1 sRGB albedo synthesized from
/// `person.recipe.skin_tone` and neutral SRMF `[128, 150, 255, 128]`.
pub fn render_person_surface_maps_rgba(
    gpu: &WgpuRenderDevice,
    person: &Person,
    flex: Option<&VoluntaryFlex>,
    baked: Option<&BakedSurfaceMaps>,
    opts: &PersonGpuRenderOptions,
) -> Result<Vec<u8>, String> {
    let (positions, normals, uvs, indices) =
        build_person_render_positions(person, flex, baked, opts.disp_scale);
    let fallback_albedo = linear_rgb_to_srgb_rgba8(person.skin_albedo());
    let (albedo_rgba, normal_rgba, srmf_rgba) = match baked {
        Some(maps) => (
            Some((
                maps.albedo.rgba.as_slice(),
                maps.albedo.width,
                maps.albedo.height,
            )),
            Some((
                maps.normal.rgba.as_slice(),
                maps.normal.width,
                maps.normal.height,
            )),
            Some((
                maps.srmf.rgba.as_slice(),
                maps.srmf.width,
                maps.srmf.height,
            )),
        ),
        None => (
            Some((fallback_albedo.as_slice(), 1, 1)),
            None,
            Some((NEUTRAL_SRMF_RGBA.as_slice(), 1, 1)),
        ),
    };
    let mesh = PersonaMeshInput {
        positions: &positions,
        normals: &normals,
        uvs: &uvs,
        indices: &indices,
        albedo_rgba,
        normal_rgba,
        srmf_rgba,
        authored_skin: None,
    };
    let mut complexion = opts.complexion;
    // The albedo texture (baked or synthesized from `person.recipe.skin_tone`)
    // carries base pigment; keep only the caller's offset from default.
    let default_melanin = SkinComplexionParams::default().melanin;
    let melanin_in = if opts.complexion.melanin.is_finite() {
        opts.complexion.melanin
    } else {
        default_melanin
    };
    complexion.melanin = (0.24 + melanin_in - default_melanin).clamp(0.0, 1.0);
    let dispatch =
        PersonaGpuFrameDispatch::from_persona(&complexion, PersonaLodTier::HeroLod0, &[], &[]);
    let lighting = opts
        .lighting_override
        .or_else(|| opts.lookdev.lighting_override());
    gpu.render_persona_mesh_with_camera_and_lighting_rgba(
        &dispatch,
        &mesh,
        opts.width,
        opts.height,
        Some(&opts.camera),
        lighting.as_ref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persona_gpu::PersonaCharacterSubmesh;
    use foreplay_people::{
        BodyArchetype, PersonRecipe,
        scan_bake::{BakedImage, BakedSurfaceMaps},
    };
    use foreplay_persona::face_library::{PersonaFaceId, PersonaFaceMesh, PersonaFacePose};

    fn mean_abs_diff_rgb(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut sum = 0_u64;
        let mut count = 0_u64;
        for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            for c in 0..3 {
                sum += u64::from(pa[c].abs_diff(pb[c]));
                count += 1;
            }
        }
        sum as f64 / count.max(1) as f64
    }

    fn make_synthetic_baked_maps(size: u32, normal_amp: f32, srmf_amp: f32, disp_amp_i16: f32) -> BakedSurfaceMaps {
        let total = (size as usize) * (size as usize);
        let mut albedo = BakedImage::new(size, size, [200, 152, 130, 255]);
        let mut normal = BakedImage::new(size, size, [128, 128, 255, 255]);
        let mut srmf = BakedImage::new(size, size, NEUTRAL_SRMF_RGBA);
        let mut disp_mm_i16 = vec![0_i16; total];
        for y in 0..size {
            let v = (y as f32 + 0.5) / size as f32;
            for x in 0..size {
                let u = (x as f32 + 0.5) / size as f32;
                let idx = (y as usize) * (size as usize) + (x as usize);
                let o = idx * 4;
                let checker = (((x / 8) + (y / 8)) & 1) as f32;
                let wave = (u * std::f32::consts::TAU * 10.0).sin()
                    * (v * std::f32::consts::TAU * 10.0).cos();
                albedo.rgba[o] = (140.0 + 90.0 * checker + 15.0 * wave).clamp(0.0, 255.0) as u8;
                albedo.rgba[o + 1] =
                    (92.0 + 70.0 * (1.0 - checker) + 18.0 * wave).clamp(0.0, 255.0) as u8;
                albedo.rgba[o + 2] = (70.0 + 60.0 * checker).clamp(0.0, 255.0) as u8;
                albedo.rgba[o + 3] = 255;

                let nx = (u * std::f32::consts::TAU * 12.0).sin() * 0.55 * normal_amp;
                let ny = (v * std::f32::consts::TAU * 12.0).cos() * 0.55 * normal_amp;
                let nz = (1.0 - nx * nx - ny * ny).max(0.05).sqrt();
                normal.rgba[o] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                normal.rgba[o + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                normal.rgba[o + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                normal.rgba[o + 3] = 255;

                let spec = 128.0 + 115.0 * wave * srmf_amp;
                let rough = 150.0 - 110.0 * checker * srmf_amp;
                let cavity = 255.0 - 140.0 * (1.0 - checker) * srmf_amp;
                let flush = 128.0 + 100.0 * wave * srmf_amp;
                srmf.rgba[o] = spec.round().clamp(0.0, 255.0) as u8;
                srmf.rgba[o + 1] = rough.round().clamp(0.0, 255.0) as u8;
                srmf.rgba[o + 2] = cavity.round().clamp(0.0, 255.0) as u8;
                srmf.rgba[o + 3] = flush.round().clamp(0.0, 255.0) as u8;

                disp_mm_i16[idx] = (wave * disp_amp_i16).round() as i16;
            }
        }
        BakedSurfaceMaps {
            size,
            albedo,
            normal,
            srmf,
            disp_mm_i16,
            coverage: 1.0,
            mean_abs_disp_mm: disp_amp_i16 * 0.004,
            max_abs_disp_mm: disp_amp_i16 * 0.01,
        }
    }

    #[test]
    fn lens_35mm_vs_135mm_changes_perspective_compression() {
        let cam_35 = PersonaCameraOverride {
            yaw_deg: 8.0,
            pitch_deg: 0.5,
            ..PersonaCameraOverride::from_focal_mm(35.0)
        };
        let cam_135 = PersonaCameraOverride {
            yaw_deg: 8.0,
            pitch_deg: 0.5,
            ..PersonaCameraOverride::from_focal_mm(135.0)
        };
        assert!(cam_35.fov_y_deg > cam_135.fov_y_deg);
        assert!(PersonaCameraOverride::from_focal_mm(f32::NAN).fov_y_deg.is_finite());
        assert_eq!(PersonaCameraOverride::from_focal_mm(1.0).fov_y_deg, 90.0);
        assert_eq!(PersonaCameraOverride::from_focal_mm(500.0).fov_y_deg, 10.0);

        let gpu = WgpuRenderDevice::new_or_fallback();
        if gpu.device().is_none() {
            return;
        }
        let face = PersonaFaceMesh::evaluate(PersonaFaceId::Ellis, &PersonaFacePose::Neutral.weights());
        let albedo = [210_u8, 158, 141, 255];
        let submeshes = [PersonaCharacterSubmesh {
            mesh: PersonaMeshInput {
                positions: &face.positions,
                normals: &face.normals,
                uvs: face.uvs,
                indices: face.indices,
                albedo_rgba: Some((&albedo, 1, 1)),
                normal_rgba: None,
                srmf_rgba: Some((&NEUTRAL_SRMF_RGBA, 1, 1)),
                authored_skin: None,
            },
            base_color_tint: [1.0; 4],
            alpha_cutoff: 0.0,
            is_hair_or_eyelash: false,
            is_eye: false,
        }];
        let mut complexion = PersonaFaceId::Ellis.complexion();
        complexion.melanin = 0.24;
        let dispatch =
            PersonaGpuFrameDispatch::from_persona(&complexion, PersonaLodTier::HeroLod0, &[], &[]);
        let img_35 = gpu
            .render_persona_comparison_with_camera_and_lighting_rgba(
                &dispatch,
                &submeshes,
                160,
                160,
                Some(&cam_35),
                None,
            )
            .expect("35mm render must succeed");
        let img_135 = gpu
            .render_persona_comparison_with_camera_and_lighting_rgba(
                &dispatch,
                &submeshes,
                160,
                160,
                Some(&cam_135),
                None,
            )
            .expect("135mm render must succeed");
        let mad = mean_abs_diff_rgb(&img_35, &img_135);
        assert!(
            mad > 0.25,
            "35mm vs 135mm constant-framing head renders must show perspective compression (mad={mad:.3})"
        );
    }

    #[test]
    fn render_person_archetype_and_flex_produces_distinct_gpu_pixels() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        if gpu.device().is_none() {
            return;
        }
        let base = PersonRecipe {
            seed: 101,
            sex: 1.0,
            height_m: 1.78,
            variety: 0.0,
            ..PersonRecipe::default()
        };
        let lean = Person::new(&BodyArchetype::LeanEndurance.apply_to_recipe(base))
            .expect("lean person");
        let sprinter = Person::new(&BodyArchetype::AthleticSprinter.apply_to_recipe(base))
            .expect("sprinter person");

        let opts_full = PersonGpuRenderOptions {
            width: 160,
            height: 220,
            camera: PersonaCameraOverride {
                yaw_deg: 18.0,
                pitch_deg: 4.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let lean_img = render_person_surface_maps_rgba(&gpu, &lean, None, None, &opts_full)
            .expect("lean render");
        let sprinter_img = render_person_surface_maps_rgba(&gpu, &sprinter, None, None, &opts_full)
            .expect("sprinter render");
        let mad_arch = mean_abs_diff_rgb(&lean_img, &sprinter_img);
        assert!(
            mad_arch > 0.5,
            "distinct archetypes must produce distinct GPU pixels (mad={mad_arch:.3})"
        );

        let opts_upper = PersonGpuRenderOptions {
            width: 160,
            height: 200,
            camera: PersonaCameraOverride {
                yaw_deg: 18.0,
                pitch_deg: 4.0,
                zoom: 1.55,
                target_y_bias: 0.18,
                ..Default::default()
            },
            ..Default::default()
        };
        let relaxed_img = render_person_surface_maps_rgba(
            &gpu,
            &sprinter,
            Some(&VoluntaryFlex::RELAXED),
            None,
            &opts_upper,
        )
        .expect("relaxed sprinter render");
        let flexed_img = render_person_surface_maps_rgba(
            &gpu,
            &sprinter,
            Some(&VoluntaryFlex::DOUBLE_BICEPS),
            None,
            &opts_upper,
        )
        .expect("flexed sprinter render");
        let mad_flex = mean_abs_diff_rgb(&relaxed_img, &flexed_img);
        assert!(
            mad_flex > 0.05,
            "DOUBLE_BICEPS flex must alter rendered GPU pixels (mad={mad_flex:.3})"
        );
    }

    #[test]
    fn render_person_with_baked_surface_maps_consumes_albedo_normal_srmf() {
        let person = Person::new(&PersonRecipe::woman(42, 1.68, 62.0)).expect("person");
        let full_maps = make_synthetic_baked_maps(128, 1.0, 1.0, 400.0);
        let flat_normal_maps = make_synthetic_baked_maps(128, 0.0, 1.0, 400.0);
        let flat_srmf_maps = make_synthetic_baked_maps(128, 1.0, 0.0, 400.0);

        let (plain_pos, plain_n, plain_uv, plain_idx) =
            build_person_render_positions(&person, None, None, 1.0);
        let (disp_pos, disp_n, disp_uv, disp_idx) =
            build_person_render_positions(&person, None, Some(&full_maps), 1.0);
        assert_eq!(plain_pos.len(), disp_pos.len());
        assert_eq!(plain_uv, disp_uv);
        assert_eq!(plain_idx, disp_idx);
        assert!(disp_pos.iter().all(|p| p.is_finite()));
        assert!(disp_n.iter().all(|n| n.is_finite()));
        let max_disp = plain_pos
            .iter()
            .zip(&disp_pos)
            .map(|(&a, &b)| (b - a).length())
            .fold(0.0_f32, f32::max);
        assert!(max_disp > 1e-4, "disp_mm_i16 must displace vertices (max={max_disp})");
        assert_ne!(plain_n, disp_n, "displacement must recompute smooth vertex normals");

        let gpu = WgpuRenderDevice::new_or_fallback();
        if gpu.device().is_none() {
            return;
        }
        let opts = PersonGpuRenderOptions {
            width: 192,
            height: 256,
            camera: PersonaCameraOverride {
                fov_y_deg: 27.0,
                yaw_deg: 16.0,
                pitch_deg: 3.0,
                zoom: 1.4,
                target_y_bias: 0.14,
            },
            ..Default::default()
        };
        let plain_img =
            render_person_surface_maps_rgba(&gpu, &person, None, None, &opts).expect("plain");
        let full_img = render_person_surface_maps_rgba(&gpu, &person, None, Some(&full_maps), &opts)
            .expect("full baked");
        let flat_normal_img =
            render_person_surface_maps_rgba(&gpu, &person, None, Some(&flat_normal_maps), &opts)
                .expect("flat normal baked");
        let flat_srmf_img =
            render_person_surface_maps_rgba(&gpu, &person, None, Some(&flat_srmf_maps), &opts)
                .expect("flat srmf baked");

        let mad_plain_vs_full = mean_abs_diff_rgb(&plain_img, &full_img);
        let mad_normal = mean_abs_diff_rgb(&full_img, &flat_normal_img);
        let mad_srmf = mean_abs_diff_rgb(&full_img, &flat_srmf_img);
        assert!(
            mad_plain_vs_full > 1.0,
            "baked albedo/maps must change render vs plain 1x1 fallback (mad={mad_plain_vs_full:.3})"
        );
        assert!(
            mad_normal > 0.05,
            "baked OpenGL normal map must affect GPU shading (mad={mad_normal:.3})"
        );
        assert!(
            mad_srmf > 0.05,
            "baked SRMF map must affect GPU shading (mad={mad_srmf:.3})"
        );
    }
}
