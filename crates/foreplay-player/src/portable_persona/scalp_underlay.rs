// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Scalp underlay: paint hair colour into the head's albedo wherever the
//! authored groom grows, so that any gap between strands shows hair instead
//! of bare scalp. Real-time hair always has gaps (sub-pixel strands at
//! distance, a parting, a thin LOD tier); film and game grooms hide them the
//! same way, with a painted scalp under the strands.
//!
//! Density comes from the groom itself at the rest pose: each head vertex
//! counts the roots within `RADIUS_M` of it, so the edge fades out as the
//! hair thins, with no hard painted hairline. Only roots count: painting
//! under every strand that crosses the skin left a grey patch on the bare
//! forehead behind the fringe.

use std::collections::HashMap;

use bevy_math::Vec3;
use foreplay_persona::authored_groom::AuthoredGroomLook;

use super::PersonaDraw;
use super::glb::Scalp;

/// `FOREPLAY_PERSONA_SCALP_UNDERLAY=0` turns the underlay off (before/after
/// captures). Any other value, or unset, leaves it on.
pub(super) const UNDERLAY_ENV: &str = "FOREPLAY_PERSONA_SCALP_UNDERLAY";
/// Optional `r,g,b` sRGB override for the underlay colour.
pub(super) const UNDERLAY_RGB_ENV: &str = "FOREPLAY_PERSONA_SCALP_UNDERLAY_RGB";

/// 5 mm bridges the parting without painting far past the last roots.
const RADIUS_M: f32 = 0.005;
/// Root count within `RADIUS_M` that reads as full coverage.
const FULL_COUNT: f32 = 45.0;
/// How far the underlay replaces the skin at full density.
const STRENGTH: f32 = 0.99;

/// How much sky light the hair blocks at full density.
const SKY_OCCLUSION: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UnderlayReport {
    pub texels_painted: usize,
    pub vertices_covered: usize,
    pub rgb_srgb: [u8; 3],
}

pub(super) fn enabled() -> bool {
    std::env::var(UNDERLAY_ENV).map_or(true, |value| value != "0")
}

/// Paint the underlay into `head`'s albedo map. Returns `None` when the head
/// has no albedo texture or the groom cannot be posed at rest.
pub(super) fn apply(
    head: &mut PersonaDraw,
    scalp: Scalp,
    roots: &[Vec3],
    look: &AuthoredGroomLook,
) -> Option<UnderlayReport> {
    let positions: Vec<Vec3> = head
        .item
        .vertices
        .iter()
        .map(|vertex| Vec3::from_array(vertex.position) * scalp.height + scalp.center)
        .collect();
    if roots.is_empty() {
        return None;
    }
    let rgb_srgb = override_rgb().unwrap_or_else(|| underlay_rgb(look));

    let density = vertex_density(&positions, roots);
    let vertices_covered = density.iter().filter(|&&value| value > 0.0).count();

    let maps = head.maps.as_mut()?;
    let textures = std::sync::Arc::make_mut(maps);
    let albedo = textures.albedo.as_mut()?;
    let (width, height, rgba) = albedo.edit_base_level();
    let mask = raster_density(&head.item.vertices, &head.item.indices, &density, width, height);
    let coverage = raster_density(
        &head.item.vertices,
        &head.item.indices,
        &vec![1.0; density.len()],
        width,
        height,
    );
    let mask = blur_inside(
        &mask,
        &coverage,
        width as usize,
        height as usize,
        (width.max(height) / 160).max(1) as usize,
    );
    let mut texels_painted = 0;
    for (texel, &weight) in rgba.chunks_exact_mut(4).zip(&mask) {
        if weight == 0 {
            continue;
        }
        texels_painted += 1;
        let t = f32::from(weight) / 255.0 * STRENGTH;
        for channel in 0..3 {
            let skin = f32::from(texel[channel]);
            texel[channel] = (skin + (f32::from(rgb_srgb[channel]) - skin) * t).round() as u8;
        }
    }
    // The skin's untinted highlight and sky reflection are small, but the
    // tone mapper lifts dark colours, so even black paint came out mid-grey.
    // Under hair the light is blocked and what gets out has the hair's colour:
    // the painted area is matte, reflects in its own colour (metal-style
    // tinted reflectance) and is occluded from the sky.
    let (mask_w, mask_h) = (width as usize, height as usize);
    let (source_roughness, source_metallic) = (head.item.roughness, head.item.metallic);
    // Tina's skin has no such map, only the two factors.
    if textures.roughness.is_none() {
        textures.roughness =
            foreplay_render::ImportedImage::new(width, height, vec![255; mask.len() * 4])
                .map(foreplay_render::ImportedImage::with_packed_metallic_roughness);
    }
    if let Some(roughness) = textures.roughness.as_mut() {
        let (rw, rh, rough) = roughness.edit_base_level();
        let (rw, rh) = (rw as usize, rh as usize);
        for (index, texel) in rough.chunks_exact_mut(4).enumerate() {
            let (x, y) = (index % rw, index / rw);
            let weight = mask[(y * mask_h / rh) * mask_w + x * mask_w / rw];
            let t = f32::from(weight) / 255.0;
            let toward_full = |value: f32| (value + (255.0 - value) * t).round() as u8;
            // The material's factors move into the map.
            texel[1] = toward_full(f32::from(texel[1]) * source_roughness);
            texel[2] = toward_full(f32::from(texel[2]) * source_metallic);
        }
        head.item.roughness = 1.0;
        head.item.metallic = 1.0;
    }
    if textures.ambient_occlusion.is_none() {
        let occlusion: Vec<u8> = mask
            .iter()
            .flat_map(|&weight| {
                let open = 255.0 - f32::from(weight) * SKY_OCCLUSION;
                [open.round() as u8, 0, 0, 255]
            })
            .collect();
        textures.ambient_occlusion = foreplay_render::ImportedImage::new(width, height, occlusion);
    }
    Some(UnderlayReport {
        texels_painted,
        vertices_covered,
        rgb_srgb,
    })
}

fn override_rgb() -> Option<[u8; 3]> {
    let text = std::env::var(UNDERLAY_RGB_ENV).ok()?;
    let parts: Vec<u8> = text.split(',').filter_map(|part| part.trim().parse().ok()).collect();
    (parts.len() == 3).then(|| [parts[0], parts[1], parts[2]])
}

/// Shadowed-hair colour for the underlay, as sRGB8. The strand shader's
/// melanin model has no closed form for "what colour does this groom read
/// as", so the value is measured: shadowed hair in a Hero close-up of Tina
/// (THICK look, fill 0.35) is about (90, 58, 33) on screen. Fully lit paint
/// has to be far darker than that, since the tone mapper lifts it.
/// It follows the look's hue tint; `FOREPLAY_PERSONA_SCALP_UNDERLAY_RGB`
/// overrides it per groom.
fn underlay_rgb(look: &AuthoredGroomLook) -> [u8; 3] {
    const MEASURED_ROUND15: [f32; 3] = [36.0, 22.0, 12.0];
    let base = AuthoredGroomLook::ROUND15.tint_rgb;
    std::array::from_fn(|channel| {
        let hue = look.tint_rgb[channel] / base[channel].max(1e-3);
        (MEASURED_ROUND15[channel] * hue).clamp(0.0, 255.0).round() as u8
    })
}

/// Per-vertex coverage in 0..1 from the number of roots within `RADIUS_M`.
fn vertex_density(positions: &[Vec3], roots: &[Vec3]) -> Vec<f32> {
    let cell = |point: Vec3| (point / RADIUS_M).floor().as_ivec3();
    let mut grid: HashMap<bevy_math::IVec3, Vec<Vec3>> = HashMap::new();
    for &root in roots {
        grid.entry(cell(root)).or_default().push(root);
    }
    let radius_sq = RADIUS_M * RADIUS_M;
    positions
        .iter()
        .map(|&point| {
            let centre = cell(point);
            let mut count = 0usize;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let key = centre + bevy_math::IVec3::new(dx, dy, dz);
                        if let Some(bucket) = grid.get(&key) {
                            count += bucket
                                .iter()
                                .filter(|root| root.distance_squared(point) <= radius_sq)
                                .count();
                        }
                    }
                }
            }
            let x = (count as f32 / FULL_COUNT).min(1.0);
            x * x * (3.0 - 2.0 * x)
        })
        .collect()
}

/// Rasterize per-vertex density into UV space (max over overlapping
/// triangles), as an 8-bit mask the size of the albedo map.
fn raster_density(
    vertices: &[foreplay_render::HardwareVertex3D],
    indices: &[u32],
    density: &[f32],
    width: u32,
    height: u32,
) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut mask = vec![0u8; w * h];
    for triangle in indices.chunks_exact(3) {
        let ids = [triangle[0] as usize, triangle[1] as usize, triangle[2] as usize];
        let d = ids.map(|id| density[id]);
        if d.iter().all(|&value| value <= 0.0) {
            continue;
        }
        // Keep the triangle's UVs in one tile: wrap by its first corner.
        let base = vertices[ids[0]].uv.map(f32::floor);
        let p = ids.map(|id| {
            let uv = vertices[id].uv;
            [(uv[0] - base[0]) * width as f32, (uv[1] - base[1]) * height as f32]
        });
        let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if area.abs() < 1e-9 {
            continue;
        }
        let min_x = p.iter().map(|q| q[0]).fold(f32::INFINITY, f32::min).floor() as i64 - 1;
        let max_x = p.iter().map(|q| q[0]).fold(f32::NEG_INFINITY, f32::max).ceil() as i64 + 1;
        let min_y = p.iter().map(|q| q[1]).fold(f32::INFINITY, f32::min).floor() as i64 - 1;
        let max_y = p.iter().map(|q| q[1]).fold(f32::NEG_INFINITY, f32::max).ceil() as i64 + 1;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((p[1][0] - px) * (p[2][1] - py) - (p[2][0] - px) * (p[1][1] - py)) / area;
                let w1 = ((p[2][0] - px) * (p[0][1] - py) - (p[0][0] - px) * (p[2][1] - py)) / area;
                let w2 = 1.0 - w0 - w1;
                // A one-texel skirt closes seams between neighbouring triangles.
                let skirt = -1.5 / area.abs().sqrt().max(1.0);
                if w0 < skirt || w1 < skirt || w2 < skirt {
                    continue;
                }
                let value = (d[0] * w0.max(0.0) + d[1] * w1.max(0.0) + d[2] * w2.max(0.0))
                    / (w0.max(0.0) + w1.max(0.0) + w2.max(0.0)).max(1e-6);
                let tx = x.rem_euclid(w as i64) as usize;
                let ty = y.rem_euclid(h as i64) as usize;
                let texel = &mut mask[ty * w + tx];
                *texel = (*texel).max((value.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
    }
    mask
}

/// Blur that only averages texels inside the UV charts, and extends the value
/// a little outside them. A plain blur mixed in the empty space next to the
/// head's UV seam, which left a pale unpainted line down the parting.
fn blur_inside(mask: &[u8], coverage: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let value = blur(mask, w, h, radius);
    let weight = blur(coverage, w, h, radius);
    value
        .iter()
        .zip(&weight)
        .map(|(&value, &weight)| {
            if weight == 0 {
                0
            } else {
                (u32::from(value) * 255 / u32::from(weight)).min(255) as u8
            }
        })
        .collect()
}

/// Two-pass box blur, so the painted edge has no texel staircase.
fn blur(mask: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let pass = |src: &[u8], horizontal: bool| -> Vec<u8> {
        let mut out = vec![0u8; src.len()];
        let (outer, inner) = if horizontal { (h, w) } else { (w, h) };
        let at = |o: usize, i: usize| if horizontal { o * w + i } else { i * w + o };
        for o in 0..outer {
            let mut sum = 0u32;
            let mut count = 0u32;
            for i in 0..=radius.min(inner - 1) {
                sum += u32::from(src[at(o, i)]);
                count += 1;
            }
            for i in 0..inner {
                out[at(o, i)] = (sum / count) as u8;
                if i + radius + 1 < inner {
                    sum += u32::from(src[at(o, i + radius + 1)]);
                    count += 1;
                }
                if i >= radius {
                    sum -= u32::from(src[at(o, i - radius)]);
                    count -= 1;
                }
            }
        }
        out
    };
    let horizontal = pass(mask, true);
    pass(&horizontal, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_is_full_inside_dense_roots_and_zero_far_away() {
        let mut roots = Vec::new();
        for i in 0..40 {
            for j in 0..40 {
                roots.push(Vec3::new(i as f32 * 0.001, j as f32 * 0.001, 0.0));
            }
        }
        let density = vertex_density(
            &[Vec3::new(0.02, 0.02, 0.0), Vec3::new(0.5, 0.5, 0.0), Vec3::new(0.0425, 0.02, 0.0)],
            &roots,
        );
        assert!((density[0] - 1.0).abs() < 1e-6);
        assert_eq!(density[1], 0.0);
        assert!(density[2] > 0.0 && density[2] < 1.0, "edge fades: {}", density[2]);
    }

    #[test]
    fn blur_does_not_fade_at_a_uv_seam() {
        // Left half is a fully painted chart, right half is empty UV space.
        let half: Vec<u8> = (0..256).map(|i| if i % 16 < 8 { 255 } else { 0 }).collect();
        let out = blur_inside(&half, &half, 16, 16, 3);
        assert!((0..256).filter(|i| i % 16 < 8).all(|i| out[i] >= 250));
    }

    #[test]
    fn blur_keeps_flat_fields_flat() {
        let mask = vec![200u8; 64];
        assert!(blur(&mask, 8, 8, 2).iter().all(|&value| value == 200));
    }
}
