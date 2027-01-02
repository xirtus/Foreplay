// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Renders four Metal/wgpu look-development proof strips and JSON metrics:
//! 1. `lens_compression_strip.png` (`35mm | 50mm | 85mm | 135mm`)
//! 2. `lighting_rigs_strip.png` (`StudioNeutral | RembrandtWarm | RimDrama | DaylightSoft`)
//! 3. `archetypes_and_flex_gallery.png` (2×3 `Person` archetypes + `DOUBLE_BICEPS`)
//! 4. `scan_baked_person_gpu.png` (plain vs synthetic high-detail `BakedSurfaceMaps`)
//! 5. `cinema_portrait_before_after.png` (raw Rembrandt vs `PortraitRealismGpuRunner`)
//! 6. `beauty_clay_pair.png` (posed `Person` beauty vs software clay truth)
//! 7. `lookdev_lab_metrics.json`
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example persona_lookdev_lab -- OUT_DIR

#![forbid(unsafe_code)]

use std::{env, fs, io, path::PathBuf, time::Instant};

use foreplay_people::{
    BodyArchetype, Person, PersonRecipe, VoluntaryFlex,
    scan_bake::{BakedImage, BakedSurfaceMaps},
};
use foreplay_persona::{
    PersonaLodTier,
    face_library::{PersonaFaceId, PersonaFaceMesh, PersonaFacePose},
};
use foreplay_render::{
    WgpuRenderDevice,
    persona_gpu::{PersonaCameraOverride, PersonaCharacterSubmesh, PersonaGpuFrameDispatch, PersonaMeshInput},
    persona_person_gpu::{
        PersonGpuRenderOptions, PortraitCinemaPostConfig, render_person_beauty_clay_pair,
        render_person_surface_maps_rgba, render_person_with_cinema_post,
    },
    persona_portrait::{PortraitLookdevPreset, render_library_face_with_lookdev},
};
use serde_json::{Value, json};

const NEUTRAL_SRMF_RGBA: [u8; 4] = [128, 150, 255, 128];

fn mean_luma(rgba: &[u8]) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for px in rgba.chunks_exact(4) {
        let luma = 0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
        sum += luma;
        count += 1;
    }
    sum / count.max(1) as f64
}

fn pairwise_mad_rgb(a: &[u8], b: &[u8]) -> f64 {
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

fn put_tile(
    sheet: &mut image::RgbaImage,
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    x: u32,
    y: u32,
) -> io::Result<()> {
    let tile = image::RgbaImage::from_raw(w, h, rgba)
        .ok_or_else(|| io::Error::other("rendered RGBA buffer length mismatch"))?;
    image::imageops::replace(sheet, &tile, i64::from(x), i64::from(y));
    Ok(())
}

fn synthetic_high_detail_maps(size: u32) -> BakedSurfaceMaps {
    let total = (size as usize) * (size as usize);
    let mut albedo = BakedImage::new(size, size, [205, 155, 134, 255]);
    let mut normal = BakedImage::new(size, size, [128, 128, 255, 255]);
    let mut srmf = BakedImage::new(size, size, NEUTRAL_SRMF_RGBA);
    let mut disp_mm_i16 = vec![0_i16; total];
    let mut abs_sum_mm = 0.0_f64;
    let mut max_abs_mm = 0.0_f32;

    for y in 0..size {
        let v = (y as f32 + 0.5) / size as f32;
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let idx = (y as usize) * (size as usize) + (x as usize);
            let o = idx * 4;

            let macro_band = (v * std::f32::consts::TAU * 6.0).sin() * 0.5
                + (u * std::f32::consts::TAU * 4.0).cos() * 0.5;
            let micro = ((u * 73.0 + v * 41.0).sin() * (u * 53.0 - v * 67.0).cos()).clamp(-1.0, 1.0);
            let pore = ((u * std::f32::consts::TAU * 28.0).sin()
                * (v * std::f32::consts::TAU * 28.0).sin())
            .max(0.0);
            let hash_v = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177);
            let freckle = if (hash_v & 0xFF) < 7 { 1.0 } else { 0.0 };

            let r = 212.0 + 18.0 * macro_band - 22.0 * pore - 48.0 * freckle + 8.0 * micro;
            let g = 158.0 + 12.0 * macro_band - 24.0 * pore - 52.0 * freckle + 6.0 * micro;
            let b = 136.0 + 10.0 * macro_band - 20.0 * pore - 40.0 * freckle + 5.0 * micro;
            albedo.rgba[o] = r.round().clamp(0.0, 255.0) as u8;
            albedo.rgba[o + 1] = g.round().clamp(0.0, 255.0) as u8;
            albedo.rgba[o + 2] = b.round().clamp(0.0, 255.0) as u8;
            albedo.rgba[o + 3] = 255;

            let nx = ((u * std::f32::consts::TAU * 22.0).cos() * 0.34 + micro * 0.22)
                .clamp(-0.65, 0.65);
            let ny = ((v * std::f32::consts::TAU * 22.0).sin() * 0.34 - micro * 0.18)
                .clamp(-0.65, 0.65);
            let nz = (1.0 - nx * nx - ny * ny).max(0.08).sqrt();
            normal.rgba[o] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            normal.rgba[o + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            normal.rgba[o + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            normal.rgba[o + 3] = 255;

            let spec = 134.0 + 62.0 * macro_band - 40.0 * pore;
            let rough = 142.0 - 48.0 * macro_band + 64.0 * pore;
            let cavity = 255.0 - 115.0 * pore - 24.0 * (1.0 - macro_band.abs());
            let flush = 132.0 + 58.0 * (macro_band * 0.7 + micro * 0.3);
            srmf.rgba[o] = spec.round().clamp(0.0, 255.0) as u8;
            srmf.rgba[o + 1] = rough.round().clamp(0.0, 255.0) as u8;
            srmf.rgba[o + 2] = cavity.round().clamp(0.0, 255.0) as u8;
            srmf.rgba[o + 3] = flush.round().clamp(0.0, 255.0) as u8;

            let disp = (macro_band * 240.0 + micro * 110.0).round().clamp(-350.0, 350.0) as i16;
            disp_mm_i16[idx] = disp;
            let mm = (disp as f32).abs() * 0.01;
            abs_sum_mm += f64::from(mm);
            if mm > max_abs_mm {
                max_abs_mm = mm;
            }
        }
    }

    BakedSurfaceMaps {
        size,
        albedo,
        normal,
        srmf,
        disp_mm_i16,
        coverage: 1.0,
        mean_abs_disp_mm: (abs_sum_mm / total.max(1) as f64) as f32,
        max_abs_disp_mm: max_abs_mm,
    }
}

fn preset_name(preset: PortraitLookdevPreset) -> &'static str {
    match preset {
        PortraitLookdevPreset::StudioNeutral => "StudioNeutral",
        PortraitLookdevPreset::RembrandtWarm => "RembrandtWarm",
        PortraitLookdevPreset::RimDrama => "RimDrama",
        PortraitLookdevPreset::DaylightSoft => "DaylightSoft",
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(env::args_os().nth(1).ok_or_else(|| {
        io::Error::other("usage: persona_lookdev_lab <OUT_DIR>")
    })?);
    fs::create_dir_all(&out_dir)?;

    let gpu = WgpuRenderDevice::new_or_fallback();
    let backend_name = gpu.device().map_or("software-fallback", |_| "wgpu-hardware");

    // 1. lens_compression_strip.png (35mm | 50mm | 85mm | 135mm)
    let lens_size = 320_u32;
    let focals = [35.0_f32, 50.0, 85.0, 135.0];
    let face = PersonaFaceMesh::evaluate(PersonaFaceId::Ellis, &PersonaFacePose::Neutral.weights());
    let ellis_albedo = [210_u8, 158, 141, 255];
    let face_submeshes = [PersonaCharacterSubmesh {
        mesh: PersonaMeshInput {
            positions: &face.positions,
            normals: &face.normals,
            uvs: face.uvs,
            indices: face.indices,
            albedo_rgba: Some((&ellis_albedo, 1, 1)),
            normal_rgba: None,
            srmf_rgba: Some((&NEUTRAL_SRMF_RGBA, 1, 1)),
            authored_skin: None,
        },
        base_color_tint: [1.0; 4],
        alpha_cutoff: 0.0,
        is_hair_or_eyelash: false,
        is_eye: false,
    }];
    let mut face_complexion = PersonaFaceId::Ellis.complexion();
    face_complexion.melanin = 0.24;
    let face_dispatch =
        PersonaGpuFrameDispatch::from_persona(&face_complexion, PersonaLodTier::HeroLod0, &[], &[]);

    let mut lens_strip = image::RgbaImage::new(lens_size * focals.len() as u32, lens_size);
    let mut lens_tiles = Vec::with_capacity(focals.len());
    let mut lens_metrics = Vec::with_capacity(focals.len());
    for (i, &focal_mm) in focals.iter().enumerate() {
        let cam = PersonaCameraOverride {
            yaw_deg: 12.0,
            pitch_deg: 0.5,
            ..PersonaCameraOverride::from_focal_mm(focal_mm)
        };
        let t0 = Instant::now();
        let rgba = gpu
            .render_persona_comparison_with_camera_and_lighting_rgba(
                &face_dispatch,
                &face_submeshes,
                lens_size,
                lens_size,
                Some(&cam),
                None,
            )
            .map_err(io::Error::other)?;
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let luma = mean_luma(&rgba);
        lens_metrics.push(json!({
            "focal_mm": focal_mm,
            "fov_y_deg": cam.fov_y_deg,
            "render_ms": render_ms,
            "mean_luma": luma,
        }));
        put_tile(
            &mut lens_strip,
            rgba.clone(),
            lens_size,
            lens_size,
            lens_size * i as u32,
            0,
        )?;
        lens_tiles.push(rgba);
    }
    let lens_mad_35_135 = pairwise_mad_rgb(&lens_tiles[0], &lens_tiles[3]);
    lens_strip.save(out_dir.join("lens_compression_strip.png"))?;

    // 2. lighting_rigs_strip.png (StudioNeutral | RembrandtWarm | RimDrama | DaylightSoft)
    let rig_size = 320_u32;
    let ellis_weights = PersonaFacePose::Neutral.weights();
    let ellis_complexion = PersonaFaceId::Ellis.complexion();
    let mut rig_strip =
        image::RgbaImage::new(rig_size * PortraitLookdevPreset::ALL.len() as u32, rig_size);
    let mut rig_tiles = Vec::with_capacity(PortraitLookdevPreset::ALL.len());
    let mut rig_metrics = Vec::with_capacity(PortraitLookdevPreset::ALL.len());
    for (i, preset) in PortraitLookdevPreset::ALL.into_iter().enumerate() {
        let t0 = Instant::now();
        let rgba = render_library_face_with_lookdev(
            &gpu,
            PersonaFaceId::Ellis,
            &ellis_weights,
            &ellis_complexion,
            rig_size,
            rig_size,
            preset,
        )
        .map_err(io::Error::other)?;
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let luma = mean_luma(&rgba);
        rig_metrics.push(json!({
            "preset": preset_name(preset),
            "render_ms": render_ms,
            "mean_luma": luma,
        }));
        put_tile(
            &mut rig_strip,
            rgba.clone(),
            rig_size,
            rig_size,
            rig_size * i as u32,
            0,
        )?;
        rig_tiles.push(rgba);
    }
    let mut rig_pairwise_mad = serde_json::Map::new();
    for i in 1..PortraitLookdevPreset::ALL.len() {
        let key = format!(
            "{}_vs_{}",
            preset_name(PortraitLookdevPreset::ALL[0]),
            preset_name(PortraitLookdevPreset::ALL[i])
        );
        rig_pairwise_mad.insert(key, json!(pairwise_mad_rgb(&rig_tiles[0], &rig_tiles[i])));
    }
    rig_strip.save(out_dir.join("lighting_rigs_strip.png"))?;

    // 3. archetypes_and_flex_gallery.png (2×3 real 3D GPU renders)
    let gal_w = 320_u32;
    let gal_h = 420_u32;
    let base_male = PersonRecipe {
        seed: 7,
        sex: 1.0,
        height_m: 1.78,
        variety: 0.0,
        ..PersonRecipe::default()
    };
    let base_female = PersonRecipe {
        seed: 7,
        sex: 0.0,
        height_m: 1.66,
        variety: 0.0,
        ..PersonRecipe::default()
    };
    let slots: [(&str, BodyArchetype, PersonRecipe, Option<VoluntaryFlex>); 6] = [
        ("LeanEndurance", BodyArchetype::LeanEndurance, base_male, None),
        (
            "AthleticSprinter",
            BodyArchetype::AthleticSprinter,
            base_male,
            Some(VoluntaryFlex::RELAXED),
        ),
        ("Powerlifter", BodyArchetype::Powerlifter, base_male, None),
        ("PlusCurvy", BodyArchetype::PlusCurvy, base_female, None),
        (
            "PearSilhouette",
            BodyArchetype::PearSilhouette,
            base_female,
            None,
        ),
        (
            "AthleticSprinter+DOUBLE_BICEPS",
            BodyArchetype::AthleticSprinter,
            base_male,
            Some(VoluntaryFlex::DOUBLE_BICEPS),
        ),
    ];
    let gal_opts = PersonGpuRenderOptions {
        width: gal_w,
        height: gal_h,
        camera: PersonaCameraOverride {
            fov_y_deg: 35.0,
            yaw_deg: 18.0,
            pitch_deg: 4.0,
            zoom: 1.0,
            target_y_bias: 0.02,
        },
        lookdev: PortraitLookdevPreset::StudioNeutral,
        ..Default::default()
    };
    let mut gallery = image::RgbaImage::new(gal_w * 3, gal_h * 2);
    let mut gallery_tiles = Vec::with_capacity(6);
    let mut gallery_metrics = Vec::with_capacity(6);
    for (idx, (label, arch, base, flex)) in slots.iter().enumerate() {
        let person = Person::new(&arch.apply_to_recipe(*base))?;
        let t0 = Instant::now();
        let rgba = render_person_surface_maps_rgba(&gpu, &person, flex.as_ref(), None, &gal_opts)
            .map_err(io::Error::other)?;
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let luma = mean_luma(&rgba);
        gallery_metrics.push(json!({
            "label": label,
            "mass_kg": person.mass_kg,
            "height_m": person.height_m,
            "render_ms": render_ms,
            "mean_luma": luma,
        }));
        let col = (idx % 3) as u32;
        let row = (idx / 3) as u32;
        put_tile(
            &mut gallery,
            rgba.clone(),
            gal_w,
            gal_h,
            col * gal_w,
            row * gal_h,
        )?;
        gallery_tiles.push(rgba);
    }
    let mad_lean_vs_powerlifter = pairwise_mad_rgb(&gallery_tiles[0], &gallery_tiles[2]);
    let mad_sprinter_vs_flex = pairwise_mad_rgb(&gallery_tiles[1], &gallery_tiles[5]);
    gallery.save(out_dir.join("archetypes_and_flex_gallery.png"))?;

    // 4. scan_baked_person_gpu.png (plain vs synthetic high-detail BakedSurfaceMaps)
    let bake_w = 384_u32;
    let bake_h = 512_u32;
    let bake_person = Person::new(&BodyArchetype::AthleticSprinter.apply_to_recipe(base_male))?;
    let baked = synthetic_high_detail_maps(256);
    let bake_opts = PersonGpuRenderOptions {
        width: bake_w,
        height: bake_h,
        camera: PersonaCameraOverride {
            fov_y_deg: 27.0,
            yaw_deg: 16.0,
            pitch_deg: 3.0,
            zoom: 1.35,
            target_y_bias: 0.14,
        },
        lookdev: PortraitLookdevPreset::StudioNeutral,
        disp_scale: 1.0,
        ..Default::default()
    };
    let t_plain = Instant::now();
    let plain_rgba = render_person_surface_maps_rgba(&gpu, &bake_person, None, None, &bake_opts)
        .map_err(io::Error::other)?;
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1000.0;

    let t_baked = Instant::now();
    let baked_rgba =
        render_person_surface_maps_rgba(&gpu, &bake_person, None, Some(&baked), &bake_opts)
            .map_err(io::Error::other)?;
    let baked_ms = t_baked.elapsed().as_secs_f64() * 1000.0;

    let mad_plain_vs_baked = pairwise_mad_rgb(&plain_rgba, &baked_rgba);
    let mut bake_sheet = image::RgbaImage::new(bake_w * 2, bake_h);
    put_tile(&mut bake_sheet, plain_rgba.clone(), bake_w, bake_h, 0, 0)?;
    put_tile(&mut bake_sheet, baked_rgba.clone(), bake_w, bake_h, bake_w, 0)?;
    bake_sheet.save(out_dir.join("scan_baked_person_gpu.png"))?;

    // 5. cinema_portrait_before_after.png (BEFORE raw Rembrandt vs AFTER PortraitRealismGpuRunner)
    let cinema_w = 384_u32;
    let cinema_h = 512_u32;
    let cinema_opts = PersonGpuRenderOptions {
        width: cinema_w,
        height: cinema_h,
        camera: PersonaCameraOverride {
            fov_y_deg: 26.0,
            yaw_deg: 16.0,
            pitch_deg: 2.5,
            zoom: 1.55,
            target_y_bias: 0.16,
        },
        lookdev: PortraitLookdevPreset::RembrandtWarm,
        disp_scale: 1.0,
        ..Default::default()
    };
    let t_before = Instant::now();
    let before_rgba =
        render_person_surface_maps_rgba(&gpu, &bake_person, None, Some(&baked), &cinema_opts)
            .map_err(io::Error::other)?;
    let before_ms = t_before.elapsed().as_secs_f64() * 1000.0;

    let t_after = Instant::now();
    let after_rgba = render_person_with_cinema_post(
        &gpu,
        &bake_person,
        None,
        Some(&baked),
        &cinema_opts,
        &PortraitCinemaPostConfig::cinema_enabled(),
    )
    .map_err(io::Error::other)?;
    let after_ms = t_after.elapsed().as_secs_f64() * 1000.0;

    let mad_cinema = pairwise_mad_rgb(&before_rgba, &after_rgba);
    let mut cinema_sheet = image::RgbaImage::new(cinema_w * 2, cinema_h);
    put_tile(&mut cinema_sheet, before_rgba.clone(), cinema_w, cinema_h, 0, 0)?;
    put_tile(
        &mut cinema_sheet,
        after_rgba.clone(),
        cinema_w,
        cinema_h,
        cinema_w,
        0,
    )?;
    cinema_sheet.save(out_dir.join("cinema_portrait_before_after.png"))?;

    // 6. beauty_clay_pair.png (real posed Person beauty vs software clay truth)
    let bc_w = 320_u32;
    let bc_h = 420_u32;
    let bc_div = 6_u32;
    let bc_opts = PersonGpuRenderOptions {
        width: bc_w,
        height: bc_h,
        ..gal_opts
    };
    let t_bc = Instant::now();
    let (bc_rgba, bc_out_w, bc_out_h, bc_metrics) =
        render_person_beauty_clay_pair(Some(&gpu), &bake_person, &bc_opts, bc_w, bc_h, bc_div)
            .map_err(io::Error::other)?;
    let bc_ms = t_bc.elapsed().as_secs_f64() * 1000.0;
    let bc_img = image::RgbaImage::from_raw(bc_out_w, bc_out_h, bc_rgba)
        .ok_or_else(|| io::Error::other("beauty_clay_pair RGBA buffer length mismatch"))?;
    bc_img.save(out_dir.join("beauty_clay_pair.png"))?;

    let metrics: Value = json!({
        "backend": backend_name,
        "lens_compression_strip": {
            "tile_size": [lens_size, lens_size],
            "tiles": lens_metrics,
            "mad_35mm_vs_135mm": lens_mad_35_135,
        },
        "lighting_rigs_strip": {
            "tile_size": [rig_size, rig_size],
            "tiles": rig_metrics,
            "pairwise_mad_vs_studio_neutral": rig_pairwise_mad,
        },
        "archetypes_and_flex_gallery": {
            "tile_size": [gal_w, gal_h],
            "tiles": gallery_metrics,
            "mad_lean_vs_powerlifter": mad_lean_vs_powerlifter,
            "mad_sprinter_relaxed_vs_double_biceps": mad_sprinter_vs_flex,
        },
        "scan_baked_person_gpu": {
            "tile_size": [bake_w, bake_h],
            "map_size": baked.size,
            "mean_abs_disp_mm": baked.mean_abs_disp_mm,
            "max_abs_disp_mm": baked.max_abs_disp_mm,
            "plain_render_ms": plain_ms,
            "baked_render_ms": baked_ms,
            "plain_mean_luma": mean_luma(&plain_rgba),
            "baked_mean_luma": mean_luma(&baked_rgba),
            "mad_plain_vs_baked": mad_plain_vs_baked,
        },
        "cinema_portrait_before_after": {
            "tile_size": [cinema_w, cinema_h],
            "before_render_ms": before_ms,
            "after_render_ms": after_ms,
            "before_mean_luma": mean_luma(&before_rgba),
            "after_mean_luma": mean_luma(&after_rgba),
            "mad_before_vs_after": mad_cinema,
        },
        "beauty_clay_silhouette_iou": bc_metrics.silhouette_iou,
        "beauty_clay_pair": {
            "tile_size": [bc_w, bc_h],
            "divider_px": bc_div,
            "output_size": [bc_out_w, bc_out_h],
            "render_ms": bc_ms,
            "beauty_foreground_ratio": bc_metrics.beauty_foreground_ratio,
            "clay_foreground_ratio": bc_metrics.clay_foreground_ratio,
            "silhouette_iou": bc_metrics.silhouette_iou,
            "mean_beauty_luma": bc_metrics.mean_beauty_luma,
            "mean_clay_luma": bc_metrics.mean_clay_luma,
            "silhouette_matches": bc_metrics.silhouette_matches,
        },
    });
    fs::write(
        out_dir.join("lookdev_lab_metrics.json"),
        serde_json::to_string_pretty(&metrics)?,
    )?;

    Ok(())
}
