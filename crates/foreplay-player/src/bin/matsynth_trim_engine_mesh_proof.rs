// SPDX-License-Identifier: MPL-2.0
//! Real Foreplay unified-renderer **mesh-level** proof for the MatSynth trim fixture.
//!
//! Unlike `matsynth_trim_engine_proof` (one flat textured quad per region), this
//! binary builds a three-step block stack (18 faces, non-coplanar normals, real
//! depth/occlusion), maps every face onto an explicit sub-rectangle of the packed
//! 12-region trim atlas, and renders it through the production
//! `ImportedPbrTextures` path with the same camera FOV + directional light as the
//! v1 proof.
//!
//! Paired captures per view, all in the real unified HDR renderer:
//!   * `mesh_flat_*`  - albedo atlas only
//!   * `mesh_full_*`  - albedo + tangent normal + roughness atlas (proof config)
//!   * `mesh_ao_off_*`/`mesh_ao_on_*` - same full material with the ambient term
//!     raised, without / with the additive `ImportedPbrTextures.ambient_occlusion`
//!     input. AO only attenuates indirect light (ambient + GI + reflection IBL);
//!     direct lights are unchanged.
//!   * `mesh_depth_*` - the full capture's `depth_ndc` buffer, showing real
//!     geometric depth span (a flat quad would have near-constant depth).
//!
//! What this proves: authored trim maps sample correctly on a real multi-face mesh
//! with explicit atlas UVs, and the AO channel (where present) darkens only the
//! ambient-indirect term. What it does not prove: a full scene, POM/parallax,
//! shadows, mip/dilation/gutter safety, streaming, or performance.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_math::{Mat4, Vec3};
use foreplay_ir::trim_sheet::{TrimSheetRegion, TrimSheetSpec};
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, HardwareVertex3D, ImportedImage,
    ImportedPbrTextures, PerspectiveCamera3D, PmremCubemap, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedRenderFrameOutput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use image::{GrayImage, Rgb, RgbImage, RgbaImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const USAGE: &str = "\
matsynth_trim_engine_mesh_proof — real unified-renderer mesh-level proof

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_engine_mesh_proof --locked -- \\
        --fixture <dir> --out <dir> [--render-width <px>]

    --fixture <dir>      Directory written by matsynth_trim_builder
    --out <dir>          Output directory (created if missing)
    --render-width <px>  Output width (default 1024; height is 3/4 of width)
";

const DEFAULT_RENDER_WIDTH: u32 = 1024;
/// Half-texel centre inset so linear filtering never leaves the region's texels.
const TEXEL_INSET: f32 = 0.5;
/// The v1 proof's `proof_config()` ambient is tiny; scale only the ambient term
/// for the AO pair so its attenuation is visible in 8-bit output.
const AO_AMBIENT_ENERGY: f32 = 6.0;
const LIGHT_TRAVEL: [f32; 3] = [0.58, -0.48, -0.66];
const LIGHT_COLOR: [f32; 3] = [1.0, 0.95, 0.85];
const LIGHT_ENERGY: f32 = 3.4;

struct ViewDef {
    id: &'static str,
    /// Camera offset from the mesh bounds centre, before sphere-fit distance scaling.
    offset: [f32; 3],
}

const VIEWS: [ViewDef; 2] = [
    ViewDef {
        id: "front_right",
        offset: [0.85, 0.75, 1.35],
    },
    ViewDef {
        id: "left_high",
        offset: [-1.0, 1.25, 1.10],
    },
];

#[derive(Clone, Debug)]
struct Args {
    fixture: PathBuf,
    out: PathBuf,
    render_width: u32,
}

#[derive(Clone, Debug)]
struct FaceRecord {
    face: String,
    region_id: String,
    rotated: bool,
    tiles: [u32; 2],
    atlas_px: [u32; 4],
    atlas_uv: [f32; 4],
    vertex_start: u32,
    vertex_count: u32,
    index_start: u32,
    index_count: u32,
}

#[derive(Default)]
struct MeshBuild {
    vertices: Vec<HardwareVertex3D>,
    indices: Vec<u32>,
    faces: Vec<FaceRecord>,
}

fn sha256(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn parse_args() -> Result<Args, String> {
    let mut fixture = None;
    let mut out = None;
    let mut render_width = DEFAULT_RENDER_WIDTH;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--fixture" => {
                fixture = Some(PathBuf::from(args.next().ok_or("--fixture needs a path")?))
            }
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
            "--render-width" => {
                render_width = args
                    .next()
                    .ok_or("--render-width needs a number")?
                    .parse::<u32>()
                    .map_err(|_| "--render-width must be a positive integer")?;
            }
            other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
        }
    }
    let fixture = fixture.ok_or("--fixture <dir> is required")?;
    let out = out.ok_or("--out <dir> is required")?;
    if render_width == 0 {
        return Err("--render-width must be positive".into());
    }
    Ok(Args {
        fixture,
        out,
        render_width,
    })
}

fn region<'a>(spec: &'a TrimSheetSpec, id: &str) -> Result<&'a TrimSheetRegion, Box<dyn Error>> {
    spec.regions
        .iter()
        .find(|r| r.id == id)
        .ok_or_else(|| format!("region '{id}' is not in trim_sheet_spec").into())
}

/// Region-local (a,b) in [0,1] (a = across the face u axis, b = down the face
/// v axis) -> atlas UV. `rotated` swaps the region U/V axes on this face.
fn face_uv(
    region: &TrimSheetRegion,
    spec: &TrimSheetSpec,
    a: f32,
    b: f32,
    rotated: bool,
) -> [f32; 2] {
    let (ru, rv) = if rotated { (b, a) } else { (a, b) };
    let x = region.pixel_rect.x as f32;
    let y = region.pixel_rect.y as f32;
    let w = region.pixel_rect.width as f32;
    let h = region.pixel_rect.height as f32;
    [
        (x + TEXEL_INSET + ru * (w - 1.0)) / spec.pixel_width as f32,
        (y + TEXEL_INSET + rv * (h - 1.0)) / spec.pixel_height as f32,
    ]
}

#[allow(clippy::too_many_arguments)]
fn push_face(
    mesh: &mut MeshBuild,
    spec: &TrimSheetSpec,
    name: &str,
    region_id: &str,
    origin: Vec3,
    du: Vec3,
    dv: Vec3,
    normal: Vec3,
    rotated: bool,
) -> Result<(), Box<dyn Error>> {
    let reg = region(spec, region_id)?;
    let lu = du.length();
    let lv = dv.length();
    let (eff_w, eff_h) = if rotated {
        (reg.physical_rect.height, reg.physical_rect.width)
    } else {
        (reg.physical_rect.width, reg.physical_rect.height)
    };
    let nu = (lu / eff_w).round().max(1.0) as u32;
    let nv = (lv / eff_h).round().max(1.0) as u32;
    let vertex_start = mesh.vertices.len() as u32;
    let index_start = mesh.indices.len() as u32;
    let cu = du / nu as f32;
    let cv = dv / nv as f32;
    for j in 0..nv {
        for i in 0..nu {
            let base = origin + du * (i as f32 / nu as f32) + dv * (j as f32 / nv as f32);
            // CCW order viewed from outside: (u=0,v=1), (1,1), (1,0), (0,0).
            let corners = [base + cv, base + cu + cv, base + cu, base];
            let locals = [(0.0_f32, 1.0_f32), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)];
            for (corner, (a, b)) in corners.iter().zip(locals) {
                mesh.vertices.push(HardwareVertex3D {
                    position: corner.to_array(),
                    normal: normal.to_array(),
                    uv: face_uv(reg, spec, a, b, rotated),
                    ..Default::default()
                });
            }
            let b0 = mesh.vertices.len() as u32 - 4;
            mesh.indices
                .extend([b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3]);
        }
    }
    let vertex_count = mesh.vertices.len() as u32 - vertex_start;
    let index_count = mesh.indices.len() as u32 - index_start;
    let x = reg.pixel_rect.x;
    let y = reg.pixel_rect.y;
    let w = reg.pixel_rect.width;
    let h = reg.pixel_rect.height;
    mesh.faces.push(FaceRecord {
        face: name.to_owned(),
        region_id: region_id.to_owned(),
        rotated,
        tiles: [nu, nv],
        atlas_px: [x, y, w, h],
        atlas_uv: [
            (x as f32 + TEXEL_INSET) / spec.pixel_width as f32,
            (y as f32 + TEXEL_INSET) / spec.pixel_height as f32,
            (x as f32 + w as f32 - TEXEL_INSET) / spec.pixel_width as f32,
            (y as f32 + h as f32 - TEXEL_INSET) / spec.pixel_height as f32,
        ],
        vertex_start,
        vertex_count,
        index_start,
        index_count,
    });
    Ok(())
}

struct BoxFaces {
    top: (&'static str, bool),
    front: (&'static str, bool),
    right: (&'static str, bool),
    left: (&'static str, bool),
    back: (&'static str, bool),
    bottom: (&'static str, bool),
}

#[allow(clippy::too_many_arguments)]
fn add_box(
    mesh: &mut MeshBuild,
    spec: &TrimSheetSpec,
    name: &str,
    min: Vec3,
    max: Vec3,
    faces: &BoxFaces,
) -> Result<(), Box<dyn Error>> {
    let w = max.x - min.x;
    let h = max.y - min.y;
    let d = max.z - min.z;
    // Each `origin` is the (u=0,v=0) "top-left" corner of that face; du/dv are
    // the full face edge vectors. Winding is fixed by `push_face`.
    push_face(
        mesh,
        spec,
        &format!("{name}.front"),
        faces.front.0,
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(w, 0.0, 0.0),
        Vec3::new(0.0, -h, 0.0),
        Vec3::Z,
        faces.front.1,
    )?;
    push_face(
        mesh,
        spec,
        &format!("{name}.back"),
        faces.back.0,
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(-w, 0.0, 0.0),
        Vec3::new(0.0, -h, 0.0),
        -Vec3::Z,
        faces.back.1,
    )?;
    push_face(
        mesh,
        spec,
        &format!("{name}.top"),
        faces.top.0,
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(w, 0.0, 0.0),
        Vec3::new(0.0, 0.0, d),
        Vec3::Y,
        faces.top.1,
    )?;
    push_face(
        mesh,
        spec,
        &format!("{name}.bottom"),
        faces.bottom.0,
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(w, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -d),
        -Vec3::Y,
        faces.bottom.1,
    )?;
    push_face(
        mesh,
        spec,
        &format!("{name}.right"),
        faces.right.0,
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(0.0, 0.0, -d),
        Vec3::new(0.0, -h, 0.0),
        Vec3::X,
        faces.right.1,
    )?;
    push_face(
        mesh,
        spec,
        &format!("{name}.left"),
        faces.left.0,
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(0.0, 0.0, d),
        Vec3::new(0.0, -h, 0.0),
        -Vec3::X,
        faces.left.1,
    )?;
    Ok(())
}

/// A three-step block stack: real depth, three non-coplanar visible normals per
/// block, 18 faces, every one mapped to an explicit packed-atlas region.
fn build_mesh(spec: &TrimSheetSpec) -> Result<MeshBuild, Box<dyn Error>> {
    let mut mesh = MeshBuild::default();
    let a = BoxFaces {
        top: ("trim_bottom_cobblestone_01", true),
        front: ("trim_mid_large_sandstone_blocks", false),
        right: ("trim_mid_old_stone_wall", false),
        left: ("trim_mid_sandstone_blocks_04", false),
        back: ("trim_bottom_cliff_side", false),
        bottom: ("trim_bottom_quarry_wall", false),
    };
    let b = BoxFaces {
        top: ("trim_bottom_gravel_ground_01", true),
        front: ("trim_mid_medieval_blocks_05", false),
        right: ("trim_mid_large_sandstone_blocks", false),
        left: ("trim_mid_old_stone_wall", false),
        back: ("trim_bottom_quarry_wall", false),
        bottom: ("trim_top_white_stucco", false),
    };
    let c = BoxFaces {
        top: ("trim_bottom_rock_face", true),
        front: ("trim_mid_sandstone_blocks_04", false),
        right: ("trim_mid_medieval_blocks_05", false),
        left: ("trim_mid_large_sandstone_blocks", false),
        back: ("trim_bottom_worn_cracked_plaster", false),
        bottom: ("trim_top_red_plaster_weathered", false),
    };
    add_box(
        &mut mesh,
        spec,
        "block_a",
        Vec3::new(-0.60, 0.00, 0.30),
        Vec3::new(0.60, 0.50, 1.00),
        &a,
    )?;
    add_box(
        &mut mesh,
        spec,
        "block_b",
        Vec3::new(-0.45, 0.50, -0.05),
        Vec3::new(0.45, 1.00, 0.55),
        &b,
    )?;
    add_box(
        &mut mesh,
        spec,
        "block_c",
        Vec3::new(-0.30, 1.00, -0.35),
        Vec3::new(0.30, 1.50, 0.15),
        &c,
    )?;
    // Every face's UVs must live inside its region's texel-centre inset rect.
    for f in &mesh.faces {
        let [u0, v0, u1, v1] = f.atlas_uv;
        let start = f.vertex_start as usize;
        for v in &mesh.vertices[start..start + f.vertex_count as usize] {
            if v.uv[0] < u0 - 1e-6
                || v.uv[0] > u1 + 1e-6
                || v.uv[1] < v0 - 1e-6
                || v.uv[1] > v1 + 1e-6
            {
                return Err(format!("face {} UV leaves its atlas region", f.face).into());
            }
        }
    }
    Ok(mesh)
}

fn bounds(vertices: &[HardwareVertex3D]) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for v in vertices {
        let p = Vec3::from_array(v.position);
        min = min.min(p);
        max = max.max(p);
    }
    (min, max)
}

struct AtlasMaps {
    width: u32,
    height: u32,
    albedo: Vec<u8>,
    normal: Vec<u8>,
    roughness: Vec<u8>,
    ao: Vec<u8>,
    ao_mean_unorm: f64,
    ao_min: u8,
    ao_max: u8,
}

fn load_atlas(fixture: &Path, spec: &TrimSheetSpec) -> Result<AtlasMaps, Box<dyn Error>> {
    let (width, height) = (spec.pixel_width, spec.pixel_height);
    let albedo = image::open(fixture.join("albedo_srgb.png"))?.to_rgb8();
    let normal = image::open(fixture.join("normal_gl.png"))?.to_rgb8();
    let roughness = image::open(fixture.join("roughness.png"))?.to_luma8();
    let ao = image::open(fixture.join("ao.png"))?.to_luma8();
    if albedo.dimensions() != (width, height)
        || normal.dimensions() != (width, height)
        || roughness.dimensions() != (width, height)
        || ao.dimensions() != (width, height)
    {
        return Err("atlas map dimensions do not match trim_sheet_spec".into());
    }
    let rgb_to_rgba = |raw: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len() / 3 * 4);
        for p in raw.chunks_exact(3) {
            out.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        out
    };
    let mut roughness_rgba = Vec::with_capacity(roughness.as_raw().len() * 4);
    for &v in roughness.as_raw() {
        roughness_rgba.extend_from_slice(&[0, v, 0, 255]);
    }
    let mut ao_rgba = Vec::with_capacity(ao.as_raw().len() * 4);
    let mut ao_sum = 0_u64;
    let mut ao_min = u8::MAX;
    let mut ao_max = 0_u8;
    for &v in ao.as_raw() {
        ao_rgba.extend_from_slice(&[v, v, v, 255]);
        ao_sum += u64::from(v);
        ao_min = ao_min.min(v);
        ao_max = ao_max.max(v);
    }
    let ao_mean_unorm = ao_sum as f64 / (ao.as_raw().len().max(1) as f64 * 255.0);
    Ok(AtlasMaps {
        width,
        height,
        albedo: rgb_to_rgba(albedo.as_raw()),
        normal: rgb_to_rgba(normal.as_raw()),
        roughness: roughness_rgba,
        ao: ao_rgba,
        ao_mean_unorm,
        ao_min,
        ao_max,
    })
}

fn imported_image(width: u32, height: u32, rgba: &[u8]) -> Result<ImportedImage, String> {
    ImportedImage::new(width, height, rgba.to_vec())
        .ok_or_else(|| "ImportedImage rejected the atlas payload".to_owned())
}

fn atlas_sampler() -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        label: Some("trim_mesh_proof_atlas_sampler"),
        // Every authored region has wrap_u=true, wrap_v=false; our UVs stay inside
        // a region, so this is the spec's sampler with no cross-region sampling.
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    }
}

fn flat_material(atlas: &AtlasMaps) -> Result<ImportedPbrTextures, Box<dyn Error>> {
    Ok(ImportedPbrTextures {
        albedo: Some(imported_image(atlas.width, atlas.height, &atlas.albedo)?),
        uv_sampler: Some(atlas_sampler()),
        ..Default::default()
    })
}

fn full_material(atlas: &AtlasMaps) -> Result<ImportedPbrTextures, Box<dyn Error>> {
    Ok(ImportedPbrTextures {
        albedo: Some(imported_image(atlas.width, atlas.height, &atlas.albedo)?),
        normal: Some(imported_image(atlas.width, atlas.height, &atlas.normal)?),
        roughness: Some(imported_image(atlas.width, atlas.height, &atlas.roughness)?),
        uv_sampler: Some(atlas_sampler()),
        ..Default::default()
    })
}

fn ao_material(atlas: &AtlasMaps) -> Result<ImportedPbrTextures, Box<dyn Error>> {
    Ok(ImportedPbrTextures {
        albedo: Some(imported_image(atlas.width, atlas.height, &atlas.albedo)?),
        normal: Some(imported_image(atlas.width, atlas.height, &atlas.normal)?),
        roughness: Some(imported_image(atlas.width, atlas.height, &atlas.roughness)?),
        ambient_occlusion: Some(imported_image(atlas.width, atlas.height, &atlas.ao)?),
        uv_sampler: Some(atlas_sampler()),
        ..Default::default()
    })
}

fn proof_config() -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.05, 0.06, 0.075], 0.18);
    cfg.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
    cfg.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
    cfg.scene.shadow.layer_resolution = 512;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_sss = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_decals = false;
    cfg.enable_taa = false;
    cfg
}

fn ao_config() -> UnifiedPipelineConfig {
    let mut cfg = proof_config();
    cfg.scene.gi.ambient_energy = AO_AMBIENT_ENERGY;
    cfg
}

fn camera_for_view(
    center: Vec3,
    radius: f32,
    offset: Vec3,
    aspect: f32,
) -> (PerspectiveCamera3D, Vec3) {
    let fov_y_degrees = 30.0_f32;
    let fov_y = fov_y_degrees.to_radians();
    let fov_x = 2.0 * ((fov_y * 0.5).tan() * aspect).atan();
    let half_min = (fov_y.min(fov_x) * 0.5).sin().max(1e-3);
    let distance = radius / half_min * 1.02;
    let position = center + offset.normalize() * distance;
    let mut camera = PerspectiveCamera3D::new(position, fov_y_degrees, aspect);
    camera.look_at(center, Vec3::Y);
    (camera, position)
}

fn save_rgba(output: &[u8], width: u32, height: u32, path: &Path) -> Result<(), Box<dyn Error>> {
    let image = RgbaImage::from_raw(width, height, output.to_vec())
        .ok_or("renderer returned an unexpected RGBA byte count")?;
    image.save(path)?;
    Ok(())
}

fn rgba8_to_rgb(rgba: &[u8], width: u32, height: u32) -> RgbImage {
    let mut out = RgbImage::new(width, height);
    for (i, pixel) in rgba.chunks_exact(4).enumerate() {
        out.put_pixel(
            (i as u32) % width,
            (i as u32) / width,
            Rgb([pixel[0], pixel[1], pixel[2]]),
        );
    }
    out
}

fn side_by_side(left: &RgbImage, right: &RgbImage) -> RgbImage {
    let (w, h) = left.dimensions();
    let mut out = RgbImage::new(w * 2 + 4, h);
    for y in 0..h {
        for x in 0..w {
            out.put_pixel(x, y, *left.get_pixel(x, y));
            out.put_pixel(w + 4 + x, y, *right.get_pixel(x, y));
        }
        for x in w..w + 4 {
            out.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    out
}

fn artifact_record(path: &Path, role: &str) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let dimensions = image::image_dimensions(path)?;
    Ok(json!({
        "role": role,
        "file": path.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
        "width": dimensions.0,
        "height": dimensions.1,
        "bytes": bytes.len(),
        "sha256": sha256(&bytes),
    }))
}

fn mean_abs_rgb(a: &[u8], b: &[u8]) -> f64 {
    let mut sum = 0_u64;
    let mut count = 0_u64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for k in 0..3 {
            sum += u64::from(pa[k].abs_diff(pb[k]));
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

fn max_abs_rgb(a: &[u8], b: &[u8]) -> u64 {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .flat_map(|(pa, pb)| (0..3).map(move |k| u64::from(pa[k].abs_diff(pb[k]))))
        .max()
        .unwrap_or(0)
}

fn changed_rgb_pixels(a: &[u8], b: &[u8]) -> u64 {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(pa, pb)| pa[..3] != pb[..3])
        .count() as u64
}

/// Counts pixels where the AO-on frame has any channel brighter than AO-off.
/// AO multiplies the indirect terms, so this should be zero (monotone darkening).
fn pixels_brighter(on: &[u8], off: &[u8]) -> u64 {
    on.chunks_exact(4)
        .zip(off.chunks_exact(4))
        .filter(|(p_on, p_off)| (0..3).any(|k| p_on[k] > p_off[k]))
        .count() as u64
}

fn ao_diff_image(off: &[u8], on: &[u8], width: u32, height: u32) -> RgbImage {
    let mut out = RgbImage::new(width, height);
    for (i, (po, pn)) in off.chunks_exact(4).zip(on.chunks_exact(4)).enumerate() {
        let d = (0..3)
            .map(|k| (po[k].abs_diff(pn[k]) as u16 * 8).min(255) as u8)
            .collect::<Vec<_>>();
        out.put_pixel(
            (i as u32) % width,
            (i as u32) / width,
            Rgb([d[0], d[1], d[2]]),
        );
    }
    out
}

struct DepthStats {
    covered_pixels: u64,
    min: f32,
    max: f32,
    mean: f32,
    std: f32,
    min_m: f32,
    max_m: f32,
    mean_m: f32,
    std_m: f32,
}

/// Linearize wgpu [0,1] perspective depth for the default camera near/far.
fn linear_depth_m(ndc: f32, near: f32, far: f32) -> f32 {
    near * far / (far - ndc * (far - near))
}

fn depth_stats(depth: &[f32], near: f32, far: f32) -> DepthStats {
    let mut n = 0_u64;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0_f64;
    let mut sum_sq = 0_f64;
    let mut min_m = f32::INFINITY;
    let mut max_m = f32::NEG_INFINITY;
    let mut sum_m = 0_f64;
    let mut sum_sq_m = 0_f64;
    for &d in depth {
        if d < 0.99999 && d.is_finite() {
            n += 1;
            min = min.min(d);
            max = max.max(d);
            sum += d as f64;
            sum_sq += (d as f64) * (d as f64);
            let m = linear_depth_m(d, near, far);
            min_m = min_m.min(m);
            max_m = max_m.max(m);
            sum_m += m as f64;
            sum_sq_m += (m as f64) * (m as f64);
        }
    }
    let count = n.max(1) as f64;
    let mean = sum / count;
    let var = (sum_sq / count - mean * mean).max(0.0);
    let mean_m = sum_m / count;
    let var_m = (sum_sq_m / count - mean_m * mean_m).max(0.0);
    if n == 0 {
        DepthStats {
            covered_pixels: 0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std: 0.0,
            min_m: 0.0,
            max_m: 0.0,
            mean_m: 0.0,
            std_m: 0.0,
        }
    } else {
        DepthStats {
            covered_pixels: n,
            min,
            max,
            mean: mean as f32,
            std: var.sqrt() as f32,
            min_m,
            max_m,
            mean_m: mean_m as f32,
            std_m: var_m.sqrt() as f32,
        }
    }
}

/// Linear grey visualisation: background (depth >= 0.99999) = 0; covered pixels
/// are 40..=255, nearest = 255. Documented in the manifest.
fn depth_to_gray(depth: &[f32], width: u32, height: u32, stats: &DepthStats) -> GrayImage {
    let mut out = GrayImage::new(width, height);
    let span = (stats.max - stats.min).max(1e-6);
    for (i, &d) in depth.iter().enumerate() {
        let v = if d >= 0.99999 || !d.is_finite() {
            0
        } else {
            let t = ((d - stats.min) / span).clamp(0.0, 1.0);
            (40.0 + (1.0 - t) * 215.0).round() as u8
        };
        out.put_pixel((i as u32) % width, (i as u32) / width, image::Luma([v]));
    }
    out
}

fn render_once(
    renderer: &mut UnifiedSceneRenderer,
    device: &WgpuRenderDevice,
    input: &UnifiedRenderFrameInput,
) -> Result<UnifiedRenderFrameOutput, Box<dyn Error>> {
    let frame = renderer.render_frame(Some(device), input)?;
    if !frame.used_hardware_gpu {
        return Err("unified renderer did not use the hardware GPU".into());
    }
    Ok(frame)
}

fn render_view(
    device: &WgpuRenderDevice,
    renderer: &mut UnifiedSceneRenderer,
    atlas: &AtlasMaps,
    center: Vec3,
    radius: f32,
    draw_item: &HardwareDrawItem3D,
    view: &ViewDef,
    out: &Path,
    render_width: u32,
) -> Result<Value, Box<dyn Error>> {
    let out_w = render_width;
    let out_h = (out_w * 3 / 4).max(1);
    let aspect = out_w as f32 / out_h as f32;
    let offset = Vec3::from_array(view.offset);
    let (camera, cam_pos) = camera_for_view(center, radius, offset, aspect);
    let mut input = UnifiedRenderFrameInput::new(out_w, out_h, camera);
    input.config = proof_config();
    input.draw_items.push(draw_item.clone());
    input.lights.push(ClusteredLight3D::directional(
        LIGHT_TRAVEL,
        LIGHT_COLOR,
        LIGHT_ENERGY,
        false,
    ));

    input.imported_pbr_textures = vec![Some(Arc::new(flat_material(atlas)?))];
    let flat = render_once(renderer, device, &input)?;

    input.imported_pbr_textures = vec![Some(Arc::new(full_material(atlas)?))];
    let full = render_once(renderer, device, &input)?;

    input.config = ao_config();
    input.imported_pbr_textures = vec![Some(Arc::new(full_material(atlas)?))];
    let ao_off = render_once(renderer, device, &input)?;

    input.imported_pbr_textures = vec![Some(Arc::new(ao_material(atlas)?))];
    let ao_on = render_once(renderer, device, &input)?;

    let flat_path = out.join(format!("mesh_flat_{}.png", view.id));
    let full_path = out.join(format!("mesh_full_{}.png", view.id));
    let comparison_path = out.join(format!("mesh_comparison_{}.png", view.id));
    let ao_off_path = out.join(format!("mesh_ao_off_{}.png", view.id));
    let ao_on_path = out.join(format!("mesh_ao_on_{}.png", view.id));
    let ao_comparison_path = out.join(format!("mesh_ao_comparison_{}.png", view.id));
    let ao_diff_path = out.join(format!("mesh_ao_diff_{}.png", view.id));
    let depth_path = out.join(format!("mesh_depth_{}.png", view.id));

    save_rgba(&flat.rgba8, out_w, out_h, &flat_path)?;
    save_rgba(&full.rgba8, out_w, out_h, &full_path)?;
    save_rgba(&ao_off.rgba8, out_w, out_h, &ao_off_path)?;
    save_rgba(&ao_on.rgba8, out_w, out_h, &ao_on_path)?;
    let flat_rgb = rgba8_to_rgb(&flat.rgba8, out_w, out_h);
    let full_rgb = rgba8_to_rgb(&full.rgba8, out_w, out_h);
    let ao_off_rgb = rgba8_to_rgb(&ao_off.rgba8, out_w, out_h);
    let ao_on_rgb = rgba8_to_rgb(&ao_on.rgba8, out_w, out_h);
    side_by_side(&flat_rgb, &full_rgb).save(&comparison_path)?;
    side_by_side(&ao_off_rgb, &ao_on_rgb).save(&ao_comparison_path)?;
    ao_diff_image(&ao_off.rgba8, &ao_on.rgba8, out_w, out_h).save(&ao_diff_path)?;

    let depth = depth_stats(&full.depth_ndc, 0.1, 1000.0);
    if depth.covered_pixels == 0 {
        return Err("depth buffer reported no covered pixels".into());
    }
    if depth.max_m - depth.min_m < 0.5 {
        return Err("linear depth span is nearly constant — expected real 3D geometry".into());
    }
    depth_to_gray(&full.depth_ndc, out_w, out_h, &depth).save(&depth_path)?;

    let total_pixels = u64::from(out_w) * u64::from(out_h);
    let flat_full_changed = changed_rgb_pixels(&flat.rgba8, &full.rgba8);
    let ao_changed = changed_rgb_pixels(&ao_off.rgba8, &ao_on.rgba8);
    if flat_full_changed == 0 {
        return Err("albedo-only and full-material frames are identical".into());
    }
    if ao_changed == 0 {
        return Err("AO-off and AO-on frames are identical (AO input not effective)".into());
    }

    let artifacts = vec![
        artifact_record(&flat_path, "mesh_flat_albedo_only")?,
        artifact_record(&full_path, "mesh_full_albedo_normal_roughness")?,
        artifact_record(&comparison_path, "mesh_flat_vs_full_comparison")?,
        artifact_record(&ao_off_path, "mesh_full_ao_off_boosted_ambient")?,
        artifact_record(&ao_on_path, "mesh_full_ao_on_boosted_ambient")?,
        artifact_record(&ao_comparison_path, "mesh_ao_off_vs_on_comparison")?,
        artifact_record(&ao_diff_path, "mesh_ao_diff_x8")?,
        artifact_record(&depth_path, "mesh_depth_ndc_visualisation")?,
    ];

    Ok(json!({
        "view_id": view.id,
        "camera": {
            "position": cam_pos.to_array(),
            "target": center.to_array(),
            "fov_y_degrees": 30.0,
            "aspect": aspect,
            "near": 0.1,
            "far": 1000.0,
        },
        "render_px": [out_w, out_h],
        "total_pixels": total_pixels,
        "mesh_fill_fraction": depth.covered_pixels as f64 / total_pixels as f64,
        "flat_frame_used_hardware_gpu": flat.used_hardware_gpu,
        "full_frame_used_hardware_gpu": full.used_hardware_gpu,
        "ao_off_frame_used_hardware_gpu": ao_off.used_hardware_gpu,
        "ao_on_frame_used_hardware_gpu": ao_on.used_hardware_gpu,
        "flat_vs_full_changed_pixels": flat_full_changed,
        "flat_vs_full_changed_fraction": flat_full_changed as f64 / total_pixels as f64,
        "flat_vs_full_mean_abs_rgb_u8": mean_abs_rgb(&flat.rgba8, &full.rgba8),
        "flat_vs_full_max_abs_rgb_u8": max_abs_rgb(&flat.rgba8, &full.rgba8),
        "ao_off_vs_on_changed_pixels": ao_changed,
        "ao_off_vs_on_changed_fraction_of_mesh_pixels": ao_changed as f64 / depth.covered_pixels.max(1) as f64,
        "ao_off_vs_on_mean_abs_rgb_u8": mean_abs_rgb(&ao_off.rgba8, &ao_on.rgba8),
        "ao_off_vs_on_max_abs_rgb_u8": max_abs_rgb(&ao_off.rgba8, &ao_on.rgba8),
        "ao_pixels_brighter_with_ao": pixels_brighter(&ao_on.rgba8, &ao_off.rgba8),
        "depth": {
            "encoding": "depth_ndc from the full frame; png u8: background(depth>=0.99999)=0, covered=40..255 with nearest=255",
            "covered_pixels": depth.covered_pixels,
            "covered_fraction": depth.covered_pixels as f64 / total_pixels as f64,
            "min_depth_ndc": depth.min,
            "max_depth_ndc": depth.max,
            "depth_span_ndc": depth.max - depth.min,
            "mean_depth_ndc": depth.mean,
            "std_depth_ndc": depth.std,
            "min_linear_depth_m": depth.min_m,
            "max_linear_depth_m": depth.max_m,
            "linear_depth_span_m": depth.max_m - depth.min_m,
            "mean_linear_depth_m": depth.mean_m,
            "std_linear_depth_m": depth.std_m,
            "linearize": "near*far / (far - ndc*(far-near)), camera near=0.1 far=1000.0",
        },
        "artifacts": artifacts,
    }))
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_engine_mesh_proof: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;
    let spec: TrimSheetSpec =
        serde_json::from_slice(&fs::read(args.fixture.join("trim_sheet_spec.json"))?)?;
    spec.validate().map_err(std::io::Error::other)?;
    fs::create_dir_all(&args.out)?;

    let device = WgpuRenderDevice::new_or_fallback();
    if !device.is_hardware_accelerated() {
        return Err("matsynth_trim_engine_mesh_proof requires a hardware GPU".into());
    }
    let mut renderer = UnifiedSceneRenderer::new(Some(&device));
    if let Some(d) = device.device() {
        eprintln!(
            "device max_color_attachment_bytes_per_sample = {}",
            d.limits().max_color_attachment_bytes_per_sample
        );
    }

    let atlas = load_atlas(&args.fixture, &spec)?;
    let mesh = build_mesh(&spec)?;
    let (bmin, bmax) = bounds(&mesh.vertices);
    let center = (bmin + bmax) * 0.5;
    let radius = (bmax - bmin).length() * 0.5;
    let draw_item = HardwareDrawItem3D {
        vertices: mesh.vertices.clone(),
        indices: mesh.indices.clone(),
        model_matrix: Mat4::IDENTITY,
        albedo_color: [1.0, 1.0, 1.0, 1.0],
        roughness: 1.0,
        metallic: 0.0,
        emission: [0.0, 0.0, 0.0],
        skin_palette_index: None,
        cast_shadows: false,
    };

    let mut view_records = Vec::new();
    for view in &VIEWS {
        view_records.push(render_view(
            &device,
            &mut renderer,
            &atlas,
            center,
            radius,
            &draw_item,
            view,
            &args.out,
            args.render_width,
        )?);
    }

    let faces: Vec<Value> = mesh
        .faces
        .iter()
        .map(|f| {
            json!({
                "face": f.face,
                "region_id": f.region_id,
                "rotated_uv": f.rotated,
                "tiles": f.tiles,
                "atlas_pixel_rect": {"x": f.atlas_px[0], "y": f.atlas_px[1], "width": f.atlas_px[2], "height": f.atlas_px[3]},
                "atlas_uv_rect": f.atlas_uv,
                "vertex_start": f.vertex_start,
                "vertex_count": f.vertex_count,
                "index_start": f.index_start,
                "index_count": f.index_count,
            })
        })
        .collect();

    let manifest = json!({
        "schema": "foreplay.matsynth_trim_engine_mesh_proof",
        "schema_version": 1,
        "date": "2026-12-21",
        "kind": "real_unified_renderer_mesh_atlas_uv_and_ao_capture",
        "wave": "Wave B R5",
        "adapter": device.adapter_summary(),
        "fixture": args.fixture,
        "capture_protocol": {
            "renderer": "UnifiedSceneRenderer (foreplay-render), hardware wgpu device",
            "readback_mode": "BlockingCapture (default); used_hardware_gpu asserted for every frame",
            "light": {
                "directional_travel_direction_world": LIGHT_TRAVEL,
                "directional_color": LIGHT_COLOR,
                "directional_energy": LIGHT_ENERGY,
                "cast_shadows": false,
            },
            "config_base": "same as matsynth_trim_engine_proof: gi minimal_ambient([0.05,0.06,0.075], 0.18), sky_pmrem box room black, clear black, ssgi/ssr/sss/fog/decals/taa disabled",
            "config_ao_pair": "same config with only gi.ambient_energy raised to 6.0 so the AO attenuation is visible in 8-bit output",
            "ao_ambient_energy": AO_AMBIENT_ENERGY,
            "no_shadow_map_claimed": true,
            "no_mips_uploaded": true,
            "fov_y_degrees": 30.0,
            "ao_transport": "G-buffer g0.a packs AO (4 bits), receiver mode (2 bits) and SSS strength (4 bits) in an 8+ integer range because this hardware/device has max_color_attachment_bytes_per_sample=32 (4 RGBA16F targets). AO=1.0 (absent map) keeps the legacy g0.a encoding unchanged.",
        },
        "geometry": {
            "description": "three stacked axis-aligned blocks forming a step stair: block_a 1.2x0.5x0.7 m, block_b 0.9x0.5x0.6 m, block_c 0.6x0.5x0.5 m (18 faces total)",
            "block_bounds": [
                {"name": "block_a", "min": [-0.60, 0.00, 0.30], "max": [0.60, 0.50, 1.00]},
                {"name": "block_b", "min": [-0.45, 0.50, -0.05], "max": [0.45, 1.00, 0.55]},
                {"name": "block_c", "min": [-0.30, 1.00, -0.35], "max": [0.30, 1.50, 0.15]},
            ],
            "bounds_min": bmin.to_array(),
            "bounds_max": bmax.to_array(),
            "bounds_center": center.to_array(),
            "bounding_sphere_radius": radius,
            "vertex_count": mesh.vertices.len(),
            "triangle_count": mesh.indices.len() / 3,
            "face_count": mesh.faces.len(),
            "uv_policy": "explicit per-face atlas UVs: half-texel centre inset into the named region; each grid tile maps one full region; rotated_uv swaps the region U/V axes on that face; tile counts from region physical_rect; no UV crosses into another region",
            "uv_sampler": "U=Repeat, V=ClampToEdge (all 12 spec regions have wrap_u=true, wrap_v=false), linear filtering, single-level atlas (no mip chain)",
            "face_assignments": faces,
        },
        "materials": {
            "flat": "ImportedPbrTextures albedo only (packed 3072x1536 atlas)",
            "full": "ImportedPbrTextures albedo + tangent normal + roughness (G) from the packed atlas",
            "ao_off": "same full material on the raised-ambient config, no ambient_occlusion map",
            "ao_on": "same full material + ImportedPbrTextures.ambient_occlusion from ao.png (linear R; RGBA8Unorm)",
            "ao_use": "AO multiplies indirect lighting only: UNIFIED_PROBE_GI_WGSL ao_surface (base ambient + GI probes + reflection IBL, diffuse and specular). Direct directional light is not attenuated.",
        },
        "ao_source": {
            "file": "ao.png",
            "meaning": "MatSynth Material.ao local height AO (not mesh/sky/sun visibility)",
            "mean_unorm": atlas.ao_mean_unorm,
            "min_u8": atlas.ao_min,
            "max_u8": atlas.ao_max,
        },
        "views": view_records,
        "limitations": [
            "One three-step block mesh in the real unified renderer; not a full scene, terrain, character or production asset.",
            "Atlas level-0 only (no mip chain uploaded), packed atlas still has zero gutter; UVs are texel-centre inset so this proof does not make the packed atlas safe for cross-region bilinear/mip sampling.",
            "No POM/parallax, anisotropic filtering, compressed textures, shadow map, GI probes with non-zero data, streaming or performance claim.",
            "AO is a local height AO from the fixture and only attenuates indirect/ambient terms; it is not visibility/AO from scene geometry, and shadows are off.",
            "The AO pair raises only the ambient energy (6x) so the 8-bit capture can show attenuation; the flat/full pair uses the v1 proof config unchanged.",
            "UV tile counts round face size / region physical size; faces can stretch relative to authored texel density. No texel-density or UV-unwrap quality claim.",
            "No comparison to external AAA references."
        ],
    });
    fs::write(
        args.out.join("engine_mesh_proof_manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;

    let mut html = String::from(
        "<!doctype html><meta charset=\"utf-8\"><title>MatSynth mesh proof</title>\
         <style>body{font:14px system-ui;background:#111;color:#eee;margin:24px;max-width:1500px}\
         .pair{margin:24px 0;padding:12px;border:1px solid #333;border-radius:8px}\
         .pair img{width:100%;height:auto;display:block}.cap{color:#b9b9b9}\
         code{color:#f0c987}</style>\
         <h1>MatSynth trim — real unified renderer mesh + AO proof</h1>\
         <p>A three-step block stack (18 faces) sampled with explicit packed-atlas UVs through \
         <code>ImportedPbrTextures</code>. Same camera and directional light per pair; AO pair \
         raises only the ambient energy so the additive AO input is visible.</p>",
    );
    for record in manifest["views"].as_array().cloned().unwrap_or_default() {
        let id = record["view_id"].as_str().unwrap_or_default();
        html.push_str(&format!(
            "<div class=\"pair\"><h2>{id}</h2><img src=\"mesh_comparison_{id}.png\" alt=\"mesh flat vs full\">\
             <p class=\"cap\">Left: albedo-only atlas. Right: albedo + tangent normal + roughness atlas. \
             Changed pixels: {} ({}%), mean abs RGB Δ {}.</p></div>\
             <div class=\"pair\"><h2>{id} — AO off / on (ambient 6x)</h2>\
             <img src=\"mesh_ao_comparison_{id}.png\" alt=\"AO off vs on\">\
             <p class=\"cap\">Left: full material, no AO. Right: same material plus the additive AO input. \
             Changed pixels: {}, mean abs RGB Δ {}.</p></div>\
             <div class=\"pair\"><h2>{id} — depth</h2><img src=\"mesh_depth_{id}.png\" alt=\"depth\">\
             <p class=\"cap\">depth_ndc of the full frame (nearest = white, background = black). \
             Covered {:.1}% of pixels, depth span {}.</p></div>",
            record["flat_vs_full_changed_pixels"],
            (record["flat_vs_full_changed_fraction"].as_f64().unwrap_or(0.0) * 100.0 * 10.0).round() / 10.0,
            record["flat_vs_full_mean_abs_rgb_u8"],
            record["ao_off_vs_on_changed_pixels"],
            record["ao_off_vs_on_mean_abs_rgb_u8"],
            record["depth"]["covered_fraction"].as_f64().unwrap_or(0.0) * 100.0,
            record["depth"]["linear_depth_span_m"],
        ));
    }
    fs::write(args.out.join("index.html"), html)?;
    Ok(())
}
