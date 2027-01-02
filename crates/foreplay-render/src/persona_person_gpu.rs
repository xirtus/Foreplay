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
        PersonaStudioLightingOverride, persona_camera_for_bounds,
    },
    persona_portrait::PortraitLookdevPreset,
    rays_house::denoiser::{
        PORTRAIT_FLAG_SKIN, PortraitRealismConfig, PortraitRealismGpuRunner, PortraitSurfaceGuide,
    },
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

/// Opt-in cinema portrait photometric post-grade driven by
/// [`PortraitRealismGpuRunner`] (Burley 2D hemoglobin micro-SSS, tight facial
/// crevice contact AO, dual-lobe GGX specular, and LogC4 micro-contrast).
///
/// Disabled by default so existing [`render_person_surface_maps_rgba`] callers
/// remain bit-identical.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortraitCinemaPostConfig {
    /// Master enable gate (`false` by default for zero regression).
    pub enabled: bool,
    /// Photometric realism uniform configuration uploaded to [`PortraitRealismGpuRunner`].
    pub realism: PortraitRealismConfig,
}

impl Default for PortraitCinemaPostConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            realism: PortraitRealismConfig::cinema_portrait(),
        }
    }
}

impl PortraitCinemaPostConfig {
    /// Enabled cinema portrait preset with tuned hemoglobin SSS, tight crevice AO,
    /// dual-lobe GGX specular, and LogC4 micro-contrast.
    #[must_use]
    pub const fn cinema_enabled() -> Self {
        Self {
            enabled: true,
            realism: PortraitRealismConfig::cinema_portrait(),
        }
    }
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = f32::from(v) / 255.0;
    if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    (linear_to_srgb(x).clamp(0.0, 1.0) * 255.0).round() as u8
}

fn sample_rgba8_bilinear_linear(
    data: &[u8],
    w: u32,
    h: u32,
    u: f32,
    v: f32,
) -> ([f32; 3], f32) {
    if w == 0 || h == 0 {
        return ([0.72, 0.54, 0.46], 0.45);
    }
    let Some(expected) = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return ([0.72, 0.54, 0.46], 0.45);
    };
    if data.len() < expected {
        return ([0.72, 0.54, 0.46], 0.45);
    }
    let uu = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
    let vv = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let fx = (uu * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (vv * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let load = |x: u32, y: u32| -> ([f32; 3], f32) {
        let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
        (
            [
                srgb_u8_to_linear(data[off]),
                srgb_u8_to_linear(data[off + 1]),
                srgb_u8_to_linear(data[off + 2]),
            ],
            f32::from(data[off + 1]) / 255.0,
        )
    };
    let (c00, g00) = load(x0, y0);
    let (c10, g10) = load(x1, y0);
    let (c01, g01) = load(x0, y1);
    let (c11, g11) = load(x1, y1);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let rgb = std::array::from_fn(|k| {
        lerp(lerp(c00[k], c10[k], tx), lerp(c01[k], c11[k], tx), ty)
    });
    let g_lin = lerp(lerp(g00, g10, tx), lerp(g01, g11, tx), ty);
    (rgb, g_lin)
}

fn compute_person_camera(
    positions: &[Vec3],
    width: u32,
    height: u32,
    opts: &PersonGpuRenderOptions,
) -> (crate::PerspectiveCamera3D, Vec3, Vec3, Vec3, Vec3) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in positions {
        if p.is_finite() {
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        bmin = Vec3::new(-0.3, 0.0, -0.3);
        bmax = Vec3::new(0.3, 1.7, 0.3);
    }

    let safe_bias = if opts.camera.target_y_bias.is_finite() {
        opts.camera.target_y_bias
    } else {
        0.0
    };
    let target = (bmin + bmax) * 0.5 + Vec3::Y * ((bmax.y - bmin.y).max(1e-4) * safe_bias);

    let aspect = width.max(1) as f32 / height.max(1) as f32;
    let (cam, base_key, base_fill, base_rim) = persona_camera_for_bounds(
        (bmin, bmax),
        aspect,
        opts.camera.yaw_deg,
        opts.camera.pitch_deg,
        1.10,
        1.08,
        opts.camera.target_y_bias,
        opts.camera.fov_y_deg,
        opts.camera.zoom,
    );
    (cam, base_key, base_fill, base_rim, target)
}

/// Rasterizes compact 16-byte [`PortraitSurfaceGuide`] records matching the exact
/// camera framing used by [`render_person_surface_maps_rgba`], returning the
/// surface guide buffer, camera-space key light direction, and unit-depth pixel size.
#[must_use]
pub fn build_person_surface_guides(
    person: &Person,
    flex: Option<&VoluntaryFlex>,
    baked: Option<&BakedSurfaceMaps>,
    opts: &PersonGpuRenderOptions,
) -> (Vec<PortraitSurfaceGuide>, [f32; 3], f32) {
    let w = opts.width.max(1);
    let h = opts.height.max(1);
    let pixel_count = (w as usize) * (h as usize);
    let (positions, normals, uvs, indices) =
        build_person_render_positions(person, flex, baked, opts.disp_scale);

    let (cam, base_key, _, _, target) = compute_person_camera(&positions, w, h, opts);
    let cam_fwd = (target - cam.position).normalize_or(Vec3::NEG_Z);
    let cam_right = cam_fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let cam_up = cam_right.cross(cam_fwd).normalize_or(Vec3::Y);

    let lighting = opts
        .lighting_override
        .or_else(|| opts.lookdev.lighting_override());
    let key_world = lighting
        .and_then(|l| {
            let v = Vec3::from_array(l.key_direction);
            (v.is_finite() && v.length_squared() > 1e-12).then(|| v.normalize())
        })
        .unwrap_or(base_key);
    let key_cam = Vec3::new(
        key_world.dot(cam_right),
        key_world.dot(cam_up),
        key_world.dot(-cam_fwd),
    )
    .normalize_or(Vec3::new(0.4767, 0.5562, 0.6808));

    let fov_rad = opts.camera.fov_y_deg.clamp(10.0, 90.0).to_radians();
    let world_units_per_px = (2.0 * (fov_rad * 0.5).tan() / h as f32).clamp(1e-5, 0.1);

    let mut guides = vec![PortraitSurfaceGuide::new(Vec3::Z, -1.0, [0.0; 3], 1.0, 0); pixel_count];
    let mut zbuf = vec![f32::INFINITY; pixel_count];
    let vp = cam.view_projection_matrix();
    let base_skin = person.skin_albedo();
    let wf = w as f32;
    let hf = h as f32;

    for tri in indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (Some(&wp0), Some(&wp1), Some(&wp2)) =
            (positions.get(i0), positions.get(i1), positions.get(i2))
        else {
            continue;
        };
        let p0 = vp * wp0.extend(1.0);
        let p1 = vp * wp1.extend(1.0);
        let p2 = vp * wp2.extend(1.0);
        if p0.w <= 1e-4 || p1.w <= 1e-4 || p2.w <= 1e-4 {
            continue;
        }
        let s0 = Vec3::new((p0.x / p0.w * 0.5 + 0.5) * wf, (0.5 - p0.y / p0.w * 0.5) * hf, p0.z / p0.w);
        let s1 = Vec3::new((p1.x / p1.w * 0.5 + 0.5) * wf, (0.5 - p1.y / p1.w * 0.5) * hf, p1.z / p1.w);
        let s2 = Vec3::new((p2.x / p2.w * 0.5 + 0.5) * wf, (0.5 - p2.y / p2.w * 0.5) * hf, p2.z / p2.w);
        let area = (s1.x - s0.x) * (s2.y - s0.y) - (s2.x - s0.x) * (s1.y - s0.y);
        if area.abs() < 1e-5 {
            continue;
        }
        let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as u32;
        let max_x = s0.x.max(s1.x).max(s2.x).ceil().min((w - 1) as f32) as u32;
        let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as u32;
        let max_y = s0.y.max(s1.y).max(s2.y).ceil().min((h - 1) as f32) as u32;
        let n0 = normals.get(i0).copied().unwrap_or(Vec3::Z);
        let n1 = normals.get(i1).copied().unwrap_or(Vec3::Z);
        let n2 = normals.get(i2).copied().unwrap_or(Vec3::Z);
        let uv0 = uvs.get(i0).copied().unwrap_or(Vec2::ZERO);
        let uv1 = uvs.get(i1).copied().unwrap_or(Vec2::ZERO);
        let uv2 = uvs.get(i2).copied().unwrap_or(Vec2::ZERO);
        let z0 = (wp0 - cam.position).dot(cam_fwd);
        let z1 = (wp1 - cam.position).dot(cam_fwd);
        let z2 = (wp2 - cam.position).dot(cam_fwd);

        for py in min_y..=max_y {
            let fy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let fx = px as f32 + 0.5;
                let w0 = ((s1.x - fx) * (s2.y - fy) - (s2.x - fx) * (s1.y - fy)) / area;
                let w1 = ((s2.x - fx) * (s0.y - fy) - (s0.x - fx) * (s1.y - fy)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let ndc_z = w0 * s0.z + w1 * s1.z + w2 * s2.z;
                let idx = (py as usize) * (w as usize) + (px as usize);
                if ndc_z >= 0.0 && ndc_z <= 1.0 && ndc_z < zbuf[idx] {
                    let view_z = w0 * z0 + w1 * z1 + w2 * z2;
                    if !view_z.is_finite() || view_z <= 0.0 {
                        continue;
                    }
                    zbuf[idx] = ndc_z;
                    let wn = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or(Vec3::Z);
                    let n_cam = Vec3::new(wn.dot(cam_right), wn.dot(cam_up), wn.dot(-cam_fwd));
                    let uv = uv0 * w0 + uv1 * w1 + uv2 * w2;
                    let (albedo_lin, roughness) = match baked {
                        Some(maps) => {
                            let (rgb, _) = sample_rgba8_bilinear_linear(
                                &maps.albedo.rgba,
                                maps.albedo.width,
                                maps.albedo.height,
                                uv.x,
                                uv.y,
                            );
                            let (_, r_lin) = sample_rgba8_bilinear_linear(
                                &maps.srmf.rgba,
                                maps.srmf.width,
                                maps.srmf.height,
                                uv.x,
                                uv.y,
                            );
                            (rgb, r_lin.clamp(0.08, 0.98))
                        }
                        None => (base_skin, 0.45),
                    };
                    guides[idx] = PortraitSurfaceGuide::new(
                        n_cam,
                        view_z,
                        albedo_lin,
                        roughness,
                        PORTRAIT_FLAG_SKIN,
                    );
                }
            }
        }
    }

    (guides, key_cam.to_array(), world_units_per_px)
}

/// Renders a [`Person`] portrait with optional cinema photometric post-grade
/// ([`PortraitRealismGpuRunner`]: hemoglobin micro-SSS, tight crevice contact AO,
/// dual-lobe GGX specular, and LogC4 micro-contrast).
///
/// When `cinema.enabled` is `false`, `master_strength <= 0.0`, or no hardware GPU
/// device is available, returns the exact output of [`render_person_surface_maps_rgba`].
pub fn render_person_with_cinema_post(
    gpu: &WgpuRenderDevice,
    person: &Person,
    flex: Option<&VoluntaryFlex>,
    baked: Option<&BakedSurfaceMaps>,
    opts: &PersonGpuRenderOptions,
    cinema: &PortraitCinemaPostConfig,
) -> Result<Vec<u8>, String> {
    let base_rgba = render_person_surface_maps_rgba(gpu, person, flex, baked, opts)?;
    if !cinema.enabled || !cinema.realism.master_strength.is_finite() || cinema.realism.master_strength <= 0.0 {
        return Ok(base_rgba);
    }
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        return Ok(base_rgba);
    };
    if opts.width == 0 || opts.height == 0 {
        return Err(format!(
            "invalid cinema portrait dimensions: {}x{}",
            opts.width, opts.height
        ));
    }

    let (guides, key_cam, world_units_per_px) =
        build_person_surface_guides(person, flex, baked, opts);
    let input_hdr: Vec<[f32; 4]> = base_rgba
        .chunks_exact(4)
        .map(|px| {
            [
                srgb_u8_to_linear(px[0]),
                srgb_u8_to_linear(px[1]),
                srgb_u8_to_linear(px[2]),
                f32::from(px[3]) / 255.0,
            ]
        })
        .collect();

    let mut cfg = cinema.realism;
    cfg.sun_or_key_dir_xyz = key_cam;
    cfg.world_units_per_px = world_units_per_px;
    let mut runner = PortraitRealismGpuRunner::new(device, opts.width, opts.height, cfg);
    runner.upload_frame(queue, &input_hdr, &guides);
    let _gpu_ms = runner.dispatch_timed(device, queue);
    let out_hdr = runner.readback_output_hdr(device, queue);

    let mut out_rgba = Vec::with_capacity(base_rgba.len());
    for (src, dst) in base_rgba.chunks_exact(4).zip(out_hdr) {
        out_rgba.push(linear_to_srgb_u8(dst[0]));
        out_rgba.push(linear_to_srgb_u8(dst[1]));
        out_rgba.push(linear_to_srgb_u8(dst[2]));
        out_rgba.push(src[3]);
    }
    Ok(out_rgba)
}

fn aces_filmic_cpu(v: Vec3) -> Vec3 {
    let clamped = v.max(Vec3::ZERO);
    let a = clamped * (clamped * 2.51 + Vec3::splat(0.03));
    let b = clamped * (clamped * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14);
    (a / b).clamp(Vec3::ZERO, Vec3::ONE)
}

#[allow(clippy::too_many_arguments)]
fn render_person_beauty_software_fallback(
    positions: &[Vec3],
    normals: &[Vec3],
    indices: &[u32],
    person: &Person,
    opts: &PersonGpuRenderOptions,
    cam: crate::PerspectiveCamera3D,
    base_key: Vec3,
    base_fill: Vec3,
    base_rim: Vec3,
) -> Result<Vec<u8>, String> {
    let width = opts.width;
    let height = opts.height;
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("beauty software render pixel count overflow for {width}x{height}"))?;
    let byte_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| format!("beauty software render buffer overflow for {width}x{height}"))?;

    let lighting = opts
        .lighting_override
        .or_else(|| opts.lookdev.lighting_override());
    let (
        key_dir,
        fill_dir,
        rim_dir,
        key_intensity,
        key_color,
        fill_intensity,
        fill_color,
        rim_intensity,
        rim_color,
        exposure,
        ambient_scale,
        black_background,
    ) = match lighting {
        Some(l) => {
            let to_dir = |label: &str, d: [f32; 3]| -> Result<Vec3, String> {
                if d.iter().any(|v| !v.is_finite()) {
                    return Err(format!("persona lighting override {label} direction is not finite"));
                }
                let vec = Vec3::from_array(d);
                if vec.length_squared() <= 1.0e-12 {
                    return Err(format!("persona lighting override {label} direction is zero"));
                }
                Ok(vec.normalize_or(Vec3::Y))
            };
            if [l.key_intensity, l.fill_intensity, l.rim_intensity, l.ambient_scale]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(
                    "persona lighting override intensities/ambient must be finite and non-negative"
                        .to_owned(),
                );
            }
            if !l.exposure.is_finite() || l.exposure <= 0.0 {
                return Err("persona lighting override exposure must be finite and positive".to_owned());
            }
            (
                to_dir("key", l.key_direction)?,
                to_dir("fill", l.fill_direction)?,
                to_dir("rim", l.rim_direction)?,
                l.key_intensity,
                l.key_color,
                l.fill_intensity,
                l.fill_color,
                l.rim_intensity,
                l.rim_color,
                l.exposure,
                l.ambient_scale,
                l.black_background,
            )
        }
        None => (
            base_key,
            base_fill,
            base_rim,
            3.85,
            [1.0, 0.94, 0.87],
            0.62,
            [0.68, 0.82, 1.0],
            2.55,
            [0.66, 0.84, 1.0],
            1.15,
            1.0,
            false,
        ),
    };

    let mut out = vec![0_u8; byte_len];
    let mut depth = vec![f32::INFINITY; pixel_count];

    for py in 0..height {
        let v = (py as f32 + 0.5) / height as f32;
        for px in 0..width {
            let idx = ((py as usize) * (width as usize) + (px as usize)) * 4;
            if black_background {
                out[idx + 3] = 255;
            } else {
                let u = (px as f32 + 0.5) / width as f32;
                let cx = (u - 0.5) * 1.35;
                let cy = (v - 0.44) * 1.15;
                let radial = (1.0 - (cx * cx + cy * cy)).clamp(0.0, 1.0);
                let bg = Vec3::new(0.005, 0.007, 0.012)
                    .lerp(Vec3::new(0.022, 0.028, 0.044), radial * radial);
                out[idx] = linear_to_srgb_u8(bg.x);
                out[idx + 1] = linear_to_srgb_u8(bg.y);
                out[idx + 2] = linear_to_srgb_u8(bg.z);
                out[idx + 3] = 255;
            }
        }
    }

    let vp = cam.view_projection_matrix();
    let default_melanin = SkinComplexionParams::default().melanin;
    let melanin_in = if opts.complexion.melanin.is_finite() {
        opts.complexion.melanin
    } else {
        default_melanin
    };
    let melanin = (0.24 + melanin_in - default_melanin).clamp(0.0, 1.0);
    let melanin_delta = (melanin - 0.22).clamp(-0.22, 0.78);
    let melanin_gain = Vec3::new(
        (-melanin_delta * 0.85).exp(),
        (-melanin_delta * 1.45).exp(),
        (-melanin_delta * 2.25).exp(),
    );
    let base_albedo = Vec3::from_array(person.skin_albedo()) * melanin_gain;

    let safe_rgb = |c: [f32; 3], intensity: f32| {
        let gain = if intensity.is_finite() && intensity >= 0.0 {
            intensity
        } else {
            0.0
        };
        Vec3::new(
            if c[0].is_finite() && c[0] >= 0.0 { c[0] } else { 0.0 },
            if c[1].is_finite() && c[1] >= 0.0 { c[1] } else { 0.0 },
            if c[2].is_finite() && c[2] >= 0.0 { c[2] } else { 0.0 },
        ) * gain
    };
    let key_rgb = safe_rgb(key_color, key_intensity);
    let fill_rgb = safe_rgb(fill_color, fill_intensity);
    let rim_rgb = safe_rgb(rim_color, rim_intensity);
    let ambient = Vec3::splat(0.04 * ambient_scale);
    let wf = width as f32;
    let hf = height as f32;

    for tri in indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (Some(&wp0), Some(&wp1), Some(&wp2)) =
            (positions.get(i0), positions.get(i1), positions.get(i2))
        else {
            continue;
        };
        let p0 = vp * wp0.extend(1.0);
        let p1 = vp * wp1.extend(1.0);
        let p2 = vp * wp2.extend(1.0);
        if p0.w <= 1e-4 || p1.w <= 1e-4 || p2.w <= 1e-4 {
            continue;
        }
        let s0 = Vec3::new((p0.x / p0.w * 0.5 + 0.5) * wf, (0.5 - p0.y / p0.w * 0.5) * hf, p0.z / p0.w);
        let s1 = Vec3::new((p1.x / p1.w * 0.5 + 0.5) * wf, (0.5 - p1.y / p1.w * 0.5) * hf, p1.z / p1.w);
        let s2 = Vec3::new((p2.x / p2.w * 0.5 + 0.5) * wf, (0.5 - p2.y / p2.w * 0.5) * hf, p2.z / p2.w);
        let area = (s1.x - s0.x) * (s2.y - s0.y) - (s2.x - s0.x) * (s1.y - s0.y);
        if area.abs() < 1e-5 {
            continue;
        }
        let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as u32;
        let max_x = s0.x.max(s1.x).max(s2.x).ceil().min((width - 1) as f32) as u32;
        let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as u32;
        let max_y = s0.y.max(s1.y).max(s2.y).ceil().min((height - 1) as f32) as u32;
        let n0 = normals.get(i0).copied().unwrap_or(Vec3::Z);
        let n1 = normals.get(i1).copied().unwrap_or(Vec3::Z);
        let n2 = normals.get(i2).copied().unwrap_or(Vec3::Z);
        let n_tri = (n0 + n1 + n2).normalize_or(Vec3::Z);
        let wrap_k = ((n_tri.dot(key_dir) + 0.35) / 1.35).clamp(0.0, 1.0);
        let wrap_f = ((n_tri.dot(fill_dir) + 0.35) / 1.35).clamp(0.0, 1.0);
        let rim = ((n_tri.dot(rim_dir) + 0.25) / 1.25).clamp(0.0, 1.0);
        let hdr = base_albedo
            * (ambient
                + (key_rgb * wrap_k + fill_rgb * wrap_f + rim_rgb * rim)
                    * std::f32::consts::FRAC_1_PI);
        let mapped = aces_filmic_cpu(hdr * exposure);
        let px_rgb = [
            linear_to_srgb_u8(mapped.x),
            linear_to_srgb_u8(mapped.y),
            linear_to_srgb_u8(mapped.z),
            255,
        ];

        for py in min_y..=max_y {
            let fy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let fx = px as f32 + 0.5;
                let w0 = ((s1.x - fx) * (s2.y - fy) - (s2.x - fx) * (s1.y - fy)) / area;
                let w1 = ((s2.x - fx) * (s0.y - fy) - (s0.x - fx) * (s2.y - fy)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let z = w0 * s0.z + w1 * s1.z + w2 * s2.z;
                    let idx = (py as usize) * (width as usize) + (px as usize);
                    if z >= 0.0 && z <= 1.0 && z < depth[idx] {
                        depth[idx] = z;
                        out[idx * 4..idx * 4 + 4].copy_from_slice(&px_rgb);
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Renders a posed [`Person`] beauty image alongside a matched software clay
/// truth render using the identical camera projection matrix, returning
/// `(composited_rgba, out_width, out_height, metrics)`.
///
/// Uses [`render_person_surface_maps_rgba`] when `device` is `Some`, and falls
/// back gracefully to deterministic CPU shading when `device` is `None`.
pub fn render_person_beauty_clay_pair(
    device: Option<&crate::WgpuRenderDevice>,
    person: &Person,
    opts: &PersonGpuRenderOptions,
    width: u32,
    height: u32,
    divider_px: u32,
) -> Result<(Vec<u8>, u32, u32, crate::beauty_clay::PairCoverageMetrics), String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid beauty/clay render dimensions: {width}x{height}"));
    }
    let mut render_opts = *opts;
    render_opts.width = width;
    render_opts.height = height;

    let (positions, normals, _uvs, indices) =
        build_person_render_positions(person, None, None, render_opts.disp_scale);
    if positions.is_empty() || indices.len() < 3 {
        return Err("person mesh has zero triangles".to_owned());
    }
    let (cam, base_key, base_fill, base_rim, _target) =
        compute_person_camera(&positions, width, height, &render_opts);

    let beauty_rgba = match device {
        Some(gpu) => render_person_surface_maps_rgba(gpu, person, None, None, &render_opts)?,
        None => render_person_beauty_software_fallback(
            &positions,
            &normals,
            &indices,
            person,
            &render_opts,
            cam,
            base_key,
            base_fill,
            base_rim,
        )?,
    };

    let clay_cfg = crate::beauty_clay::ClayShadingConfig {
        cull_backfaces: false,
        ..Default::default()
    };
    let clay_rgba = crate::beauty_clay::render_clay_mesh_rgba(
        &positions,
        &normals,
        &indices,
        width,
        height,
        cam.view_projection_matrix(),
        &clay_cfg,
    )?;

    let lighting = render_opts
        .lighting_override
        .or_else(|| render_opts.lookdev.lighting_override());
    let bg_tolerance = if lighting.is_some_and(|l| l.black_background) {
        12
    } else {
        30
    };

    crate::beauty_clay::compose_beauty_clay_pair(
        &beauty_rgba,
        &clay_rgba,
        width,
        height,
        divider_px,
        bg_tolerance,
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

    #[test]
    fn cinema_portrait_post_guide_and_metal_pass_change_skin_without_touching_bg() {
        assert!(!PortraitCinemaPostConfig::default().enabled);
        let person = Person::new(&PersonRecipe::woman(99, 1.68, 60.0)).expect("person");
        let opts = PersonGpuRenderOptions {
            width: 160,
            height: 200,
            camera: PersonaCameraOverride {
                fov_y_deg: 28.0,
                yaw_deg: 14.0,
                pitch_deg: 3.0,
                zoom: 1.45,
                target_y_bias: 0.16,
            },
            lookdev: PortraitLookdevPreset::RembrandtWarm,
            ..Default::default()
        };
        let (guides, key_cam, wu_per_px) = build_person_surface_guides(&person, None, None, &opts);
        assert_eq!(guides.len(), (opts.width * opts.height) as usize);
        assert!(key_cam.iter().all(|v| v.is_finite()));
        assert!(wu_per_px > 0.0 && wu_per_px.is_finite());
        let skin_hits = guides.iter().filter(|g| g.depth > 0.0).count();
        let sky_hits = guides.iter().filter(|g| g.depth < 0.0).count();
        assert!(skin_hits > 1000 && sky_hits > 1000, "skin={skin_hits} sky={sky_hits}");

        let gpu = WgpuRenderDevice::new_or_fallback();
        let off = render_person_with_cinema_post(
            &gpu,
            &person,
            None,
            None,
            &opts,
            &PortraitCinemaPostConfig::default(),
        )
        .expect("disabled cinema post succeeds");
        let raw = render_person_surface_maps_rgba(&gpu, &person, None, None, &opts)
            .expect("raw render succeeds");
        assert_eq!(off, raw, "disabled cinema post must be bit-identical to raw render");

        if gpu.device().is_none() {
            return;
        }
        let on = render_person_with_cinema_post(
            &gpu,
            &person,
            None,
            None,
            &opts,
            &PortraitCinemaPostConfig::cinema_enabled(),
        )
        .expect("enabled cinema post succeeds");
        let mut skin_changed = 0usize;
        let mut bg_drift_max = 0u8;
        for ((src, dst), guide) in off.chunks_exact(4).zip(on.chunks_exact(4)).zip(&guides) {
            let diff = src[0].abs_diff(dst[0]).max(src[1].abs_diff(dst[1])).max(src[2].abs_diff(dst[2]));
            if guide.depth > 0.0 {
                if diff >= 2 {
                    skin_changed += 1;
                }
            } else {
                bg_drift_max = bg_drift_max.max(diff);
            }
        }
        assert!(skin_changed > 200, "cinema post must grade skin pixels (changed={skin_changed})");
        assert!(bg_drift_max <= 1, "sky/background pixels must stay untouched (max_drift={bg_drift_max})");
    }

    #[test]
    fn render_person_beauty_clay_pair_headless_matches_silhouette() {
        let person = Person::new(&PersonRecipe::woman(42, 1.68, 62.0)).expect("person");
        let opts = PersonGpuRenderOptions::default();
        let (rgba, out_w, out_h, metrics) =
            render_person_beauty_clay_pair(None, &person, &opts, 128, 160, 4)
                .expect("headless beauty/clay pair should succeed");
        assert_eq!(out_w, 128 * 2 + 4);
        assert_eq!(out_h, 160);
        assert_eq!(rgba.len(), (out_w * out_h * 4) as usize);
        assert!(metrics.mean_beauty_luma > 0.0 && metrics.mean_clay_luma > 0.0);
        assert!(rgba.chunks_exact(4).any(|px| px[0] > 30 || px[1] > 30 || px[2] > 30));
        assert!(
            metrics.clay_foreground_ratio > 0.05,
            "clay_foreground_ratio={} should be > 0.05",
            metrics.clay_foreground_ratio
        );
        assert!(
            metrics.silhouette_iou > 0.50,
            "silhouette_iou={} should be > 0.50",
            metrics.silhouette_iou
        );
    }
}
