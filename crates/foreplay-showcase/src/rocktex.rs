//! Photoscan rock texture set for the escarpment, boulders, stacks and the
//! rocky terrain slopes, built from the CC0 Poly Haven textures in
//! `templates/coastal-materials/` (see its `attribution.json`).
//!
//! `rock_07` ships as a scan UV atlas (rock islands on a dilated background),
//! not a tiling texture, so its islands are re-synthesised into a seamless
//! 1024² tile: feathered, randomly rotated discs cut from inside the islands
//! (the ARM ambient-occlusion channel is the island mask) are splatted onto a
//! wrapping canvas. The normal map is rotated with each disc. The other two
//! layers (`sandstone_blocks_04`, `forrest_ground_01`) already tile.
//!
//! Layers (both arrays): 0 rock_07, 1 sandstone_blocks_04, 2 forrest_ground_01.
//! Albedo array: sRGB rgb + a = 1. Data array: rg = GL normal xy (0..1),
//! b = roughness, a = ambient occlusion.

mod mipmaps;
pub(crate) use mipmaps::{mip_chain_bytes, write_mips_into};
pub use mipmaps::mips;

use crate::mesh::Rng;
use image::{Rgba, RgbaImage};

pub const SIZE: u32 = 1024;
pub const LAYERS: u32 = 3;

macro_rules! tex {
    ($f:literal) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../templates/coastal-materials/", $f))
    };
}

fn load(bytes: &[u8]) -> RgbaImage {
    let img = image::load_from_memory(bytes).expect("decode coastal material");
    let img = img.to_rgba8();
    if img.width() != SIZE || img.height() != SIZE {
        image::imageops::resize(&img, SIZE, SIZE, image::imageops::FilterType::Triangle)
    } else {
        img
    }
}

#[inline]
fn sample_slab(slab: &[[u8; 8]], w: usize, h: usize, x: f32, y: f32) -> [f32; 6] {
    let x0 = x.floor();
    let y0 = y.floor();
    let (tx, ty) = (x - x0, y - y0);
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let xi = x0 as i32;
    let yi = y0 as i32;
    let max_x = w as i32 - 1;
    let max_y = h as i32 - 1;
    let cx0 = xi.clamp(0, max_x) as usize;
    let cx1 = (xi + 1).clamp(0, max_x) as usize;
    let r0 = &slab[yi.clamp(0, max_y) as usize * w..];
    let r1 = &slab[(yi + 1).clamp(0, max_y) as usize * w..];
    let p00 = r0[cx0];
    let p10 = r0[cx1];
    let p01 = r1[cx0];
    let p11 = r1[cx1];
    [
        p00[0] as f32 * w00 + p10[0] as f32 * w10 + p01[0] as f32 * w01 + p11[0] as f32 * w11,
        p00[1] as f32 * w00 + p10[1] as f32 * w10 + p01[1] as f32 * w01 + p11[1] as f32 * w11,
        p00[2] as f32 * w00 + p10[2] as f32 * w10 + p01[2] as f32 * w01 + p11[2] as f32 * w11,
        p00[3] as f32 * w00 + p10[3] as f32 * w10 + p01[3] as f32 * w01 + p11[3] as f32 * w11,
        p00[4] as f32 * w00 + p10[4] as f32 * w10 + p01[4] as f32 * w01 + p11[4] as f32 * w11,
        p00[5] as f32 * w00 + p10[5] as f32 * w10 + p01[5] as f32 * w01 + p11[5] as f32 * w11,
    ]
}

#[inline]
fn wrap_idx(v: i32, n: i32) -> usize {
    if v < 0 {
        (v + n) as usize
    } else if v >= n {
        (v - n) as usize
    } else {
        v as usize
    }
}

/// Seamless tile from the rock_07 scan atlas: returns (albedo, data).
fn synth_rock(diff: &RgbaImage, nor: &RgbaImage, arm: &RgbaImage) -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let ni = n as i32;
    debug_assert_eq!(diff.dimensions(), (SIZE, SIZE));
    debug_assert_eq!(nor.dimensions(), (SIZE, SIZE));
    debug_assert_eq!(arm.dimensions(), (SIZE, SIZE));
    let nor_raw = nor.as_raw();
    let arm_raw = arm.as_raw();
    // island mask, eroded so discs never touch the dilated background
    // the ARM bake is dilated too, so the islands are also bounded by hand-picked
    // rectangles that lie inside the five large scan islands of the 1k atlas
    const ISLANDS: [(u32, u32, u32, u32); 5] = [(45, 395, 265, 930), (360, 530, 555, 970), (690, 575, 860, 815), (675, 70, 795, 430), (370, 120, 530, 270)];
    let mask: Vec<bool> = arm
        .enumerate_pixels()
        .map(|(x, y, p)| p[0] > 110 && ISLANDS.iter().any(|(x0, y0, x1, y1)| x >= *x0 && x <= *x1 && y >= *y0 && y <= *y1))
        .collect();
    let inside = |x: f32, y: f32, r: f32| -> bool {
        for k in 0..24 {
            let a = k as f32 / 24.0 * std::f32::consts::TAU;
            let (sa, ca) = a.sin_cos();
            for rr in [r * 0.5, r] {
                let px = (x + ca * rr).round() as i32;
                let py = (y + sa * rr).round() as i32;
                if px < 0 || py < 0 || px >= ni || py >= ni || !mask[py as usize * n + px as usize] {
                    return false;
                }
            }
        }
        mask[y as usize * n + x as usize]
    };
    // high-pass the scan: divide out its low-frequency shading so discs cut
    // from dark and light parts of the islands sit together without blotches
    let lum: Vec<f32> = diff.as_raw().chunks_exact(4).map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32 + 1.0).collect();
    let low = blur_wrap(&lum, n, 28);
    let (mut msum, mut mcnt) = (0.0f32, 0.0f32);
    for (k, m) in mask.iter().enumerate() {
        if *m {
            msum += lum[k];
            mcnt += 1.0;
        }
    }
    let target = msum / mcnt.max(1.0);
    // Fuse flattened RGB, GL normal XY and ARM roughness into one 8 B/texel cache line.
    let mut slab = vec![[0u8; 8]; n * n];
    for ((((dst, src), np), ap), &lk) in slab
        .iter_mut()
        .zip(diff.as_raw().chunks_exact(4))
        .zip(nor_raw.chunks_exact(4))
        .zip(arm_raw.chunks_exact(4))
        .zip(&low)
    {
        let g = (target / lk).clamp(0.5, 2.2);
        dst[0] = (src[0] as f32 * g).clamp(0.0, 255.0) as u8;
        dst[1] = (src[1] as f32 * g).clamp(0.0, 255.0) as u8;
        dst[2] = (src[2] as f32 * g).clamp(0.0, 255.0) as u8;
        dst[3] = np[0];
        dst[4] = np[1];
        dst[5] = ap[1];
    }
    // accumulate premultiplied-over layers: colour, normal xy, rough, ao
    let mut acc = vec![[0.0f32; 6]; n * n];
    let mut alpha = vec![0.0f32; n * n];
    let mut rng = Rng::new(0x0C_4B07);
    let mut placed = 0;
    let mut tries = 0;
    while placed < 1100 && tries < 400_000 {
        tries += 1;
        let r = rng.range(40.0, 78.0);
        let sx = rng.range(r, SIZE as f32 - r);
        let sy = rng.range(r, SIZE as f32 - r);
        if !inside(sx, sy, r) {
            continue;
        }
        placed += 1;
        let th = rng.f() * std::f32::consts::TAU;
        let (s, c) = th.sin_cos();
        let dx0 = rng.f() * SIZE as f32;
        let dy0 = rng.f() * SIZE as f32;
        let bx = dx0 as i32;
        let by = dy0 as i32;
        let ri = r.ceil() as i32;
        let r_sq = r * r;
        let r_inner = r * 0.55;
        let r_inner_sq = r_inner * r_inner;
        let inv_span = 1.0 / (r - r_inner);
        for oy in -ri..=ri {
            let fy = oy as f32;
            let oy_sq = fy * fy;
            let py = wrap_idx(by + oy, ni);
            let row_base = py * n;
            let qx_row = sx + s * fy;
            let qy_row = sy + c * fy;
            for ox in -ri..=ri {
                let fx = ox as f32;
                let d_sq = fx * fx + oy_sq;
                if d_sq > r_sq {
                    continue;
                }
                let qx = qx_row + c * fx;
                let qy = qy_row - s * fx;
                let smp = sample_slab(&slab, n, n, qx, qy);
                let nx = smp[3] / 127.5 - 1.0;
                let ny = -(smp[4] / 127.5 - 1.0);
                let rx = c * nx - s * ny;
                let ry = s * nx + c * ny;
                let k = row_base + wrap_idx(bx + ox, ni);
                let acc_k = &mut acc[k];
                if d_sq <= r_inner_sq {
                    acc_k[0] = smp[0];
                    acc_k[1] = smp[1];
                    acc_k[2] = smp[2];
                    acc_k[3] = rx;
                    acc_k[4] = -ry;
                    acc_k[5] = smp[5];
                    alpha[k] = 1.0;
                } else {
                    let d = d_sq.sqrt();
                    let t = ((d - r_inner) * inv_span).clamp(0.0, 1.0);
                    let a = 1.0 - t * t * (3.0 - 2.0 * t);
                    let oma = 1.0 - a;
                    acc_k[0] = acc_k[0] * oma + smp[0] * a;
                    acc_k[1] = acc_k[1] * oma + smp[1] * a;
                    acc_k[2] = acc_k[2] * oma + smp[2] * a;
                    acc_k[3] = acc_k[3] * oma + rx * a;
                    acc_k[4] = acc_k[4] * oma - ry * a;
                    acc_k[5] = acc_k[5] * oma + smp[5] * a;
                    alpha[k] = alpha[k] * oma + a;
                }
            }
        }
    }
    // fill any uncovered pixel with the mean
    let mut mean = [0.0f32; 6];
    let mut wsum = 0.0;
    for (v, a) in acc.iter().zip(alpha.iter()) {
        for j in 0..6 {
            mean[j] += v[j];
        }
        wsum += a;
    }
    for m in mean.iter_mut() {
        *m /= wsum.max(1.0);
    }
    let ao_map = {
        // AO isn't in the island content (R channel is the bake mask), so take a
        // cavity term from albedo luminance relative to a blurred copy
        let lum: Vec<f32> = acc.iter().zip(alpha.iter()).map(|(v, a)| {
            let k = a.max(1e-3);
            (0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]) / k
        }).collect();
        blur_wrap(&lum, n, 12)
            .iter()
            .zip(lum.iter())
            .map(|(b, l)| (1.0 + (l - b) / 255.0 * 1.6).clamp(0.45, 1.0))
            .collect::<Vec<f32>>()
    };
    let mut alb_raw = vec![0u8; n * n * 4];
    let mut dat_raw = vec![0u8; n * n * 4];
    for k in 0..n * n {
        let a = alpha[k];
        let fill = 1.0 - a.min(1.0);
        let acc_k = acc[k];
        let v = [
            acc_k[0] + mean[0] * fill,
            acc_k[1] + mean[1] * fill,
            acc_k[2] + mean[2] * fill,
            acc_k[3] + mean[3] * fill,
            acc_k[4] + mean[4] * fill,
            acc_k[5] + mean[5] * fill,
        ];
        let alb_px = &mut alb_raw[k * 4..k * 4 + 4];
        alb_px[0] = v[0].clamp(0.0, 255.0) as u8;
        alb_px[1] = v[1].clamp(0.0, 255.0) as u8;
        alb_px[2] = v[2].clamp(0.0, 255.0) as u8;
        alb_px[3] = 255;
        let nx = v[3];
        let ny = v[4];
        let len = (nx * nx + ny * ny).sqrt().max(1.0);
        let rough = v[5] / 255.0;
        let dat_px = &mut dat_raw[k * 4..k * 4 + 4];
        dat_px[0] = ((nx / len * 0.5 + 0.5) * 255.0) as u8;
        dat_px[1] = ((ny / len * 0.5 + 0.5) * 255.0) as u8;
        dat_px[2] = ((rough * 0.6 + 0.35).min(1.0) * 255.0) as u8;
        dat_px[3] = (ao_map[k] * 255.0) as u8;
    }
    (RgbaImage::from_raw(SIZE, SIZE, alb_raw).expect("alb size"), RgbaImage::from_raw(SIZE, SIZE, dat_raw).expect("dat size"))
}

/// O(N^2) separable periodic box blur using an `f64` sliding sum to avoid drift.
fn blur_wrap(v: &[f32], n: usize, r: i32) -> Vec<f32> {
    let ru = r as usize;
    if n == 0 || ru * 2 + 1 > n {
        let mut tmp = vec![0.0f32; n * n];
        let mut out = vec![0.0f32; n * n];
        let w = (2 * r + 1) as f32;
        for y in 0..n {
            for x in 0..n {
                let mut s = 0.0;
                for d in -r..=r {
                    s += v[y * n + (x as i32 + d).rem_euclid(n as i32) as usize];
                }
                tmp[y * n + x] = s / w;
            }
        }
        for y in 0..n {
            for x in 0..n {
                let mut s = 0.0;
                for d in -r..=r {
                    s += tmp[(y as i32 + d).rem_euclid(n as i32) as usize * n + x];
                }
                out[y * n + x] = s / w;
            }
        }
        return out;
    }
    let mut tmp = vec![0.0f32; n * n];
    let mut out = vec![0.0f32; n * n];
    let inv_w = 1.0 / (2 * r + 1) as f64;
    for y in 0..n {
        let row = &v[y * n..(y + 1) * n];
        let mut s = 0.0f64;
        for d in -r..=r {
            s += row[wrap_idx(d, n as i32)] as f64;
        }
        let dst = &mut tmp[y * n..(y + 1) * n];
        for x in 0..n {
            dst[x] = (s * inv_w) as f32;
            s += row[wrap_idx(x as i32 + r + 1, n as i32)] as f64 - row[wrap_idx(x as i32 - r, n as i32)] as f64;
        }
    }
    let mut col_sum = vec![0.0f64; n];
    for d in -r..=r {
        let row = &tmp[wrap_idx(d, n as i32) * n..];
        for x in 0..n {
            col_sum[x] += row[x] as f64;
        }
    }
    for y in 0..n {
        let dst = &mut out[y * n..(y + 1) * n];
        for x in 0..n {
            dst[x] = (col_sum[x] * inv_w) as f32;
        }
        let add = &tmp[wrap_idx(y as i32 + r + 1, n as i32) * n..];
        let sub = &tmp[wrap_idx(y as i32 - r, n as i32) * n..];
        for x in 0..n {
            col_sum[x] += add[x] as f64 - sub[x] as f64;
        }
    }
    out
}

/// Data layer from a GL normal map, a roughness map (grey) and AO derived
/// from the albedo cavity.
fn pack_data(nor: &RgbaImage, rough: &RgbaImage, diff: &RgbaImage) -> RgbaImage {
    let n = SIZE as usize;
    let lum: Vec<f32> = diff.as_raw().chunks_exact(4).map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).collect();
    let bl = blur_wrap(&lum, n, 10);
    let mut out = vec![0u8; n * n * 4];
    for (((dst, p), q), (&l, &b)) in out.chunks_exact_mut(4).zip(nor.as_raw().chunks_exact(4)).zip(rough.as_raw().chunks_exact(4)).zip(lum.iter().zip(&bl)) {
        let ao = (1.0 + (l - b) / 255.0 * 1.4).clamp(0.5, 1.0);
        dst[0] = p[0];
        dst[1] = p[1];
        dst[2] = q[0];
        dst[3] = (ao * 255.0) as u8;
    }
    RgbaImage::from_raw(SIZE, SIZE, out).expect("data size")
}

#[derive(Debug)]
pub struct RockTextures {
    /// Albedo layers (sRGB).
    pub albedo: Vec<RgbaImage>,
    /// Data layers (normal xy, roughness, AO).
    pub data: Vec<RgbaImage>,
}

pub fn build() -> RockTextures {
    assemble(None)
}

/// Use the fitted MatSynth rock and optional leaf-litter channels. The atlas
/// keeps ashlar and ground at the slots already used by the shared shaders.
pub(crate) fn build_from_fit(dir: &std::path::Path) -> Result<RockTextures, String> {
    if !dir.try_exists().map_err(|e| format!("{}: {e}", dir.display()))? {
        return Ok(build());
    }
    let read = |name: &str| -> Result<RgbaImage, String> {
        let path = dir.join(name);
        let img = image::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if img.width() != SIZE || img.height() != SIZE {
            return Err(format!("{}: expected {SIZE}x{SIZE}, got {}x{}", path.display(), img.width(), img.height()));
        }
        Ok(img.to_rgba8())
    };
    let diffuse = read("rock_face_04_diff_1k.png")?;
    let normal = read("rock_face_04_nor_gl_1k.png")?;
    let roughness = read("rock_face_04_rough_1k.png")?;
    let packed = pack_data(&normal, &roughness, &diffuse);
    eprintln!("[rocktex] fitted Matsynth rock_face_04 from {}", dir.display());
    let mut atlas = assemble(Some((diffuse, packed)));
    if dir.join("forrest_ground_01_diff_1k.png").exists() {
        let albedo = read("forrest_ground_01_diff_1k.png")?;
        let normal = read("forrest_ground_01_nor_gl_1k.png")?;
        let roughness = read("forrest_ground_01_rough_1k.png")?;
        atlas.data[2] = pack_data(&normal, &roughness, &albedo);
        atlas.albedo[2] = albedo;
        eprintln!("[rocktex] fitted MatSynth forrest_ground_01 from {}", dir.display());
    }
    Ok(atlas)
}

fn assemble(natural: Option<(RgbaImage, RgbaImage)>) -> RockTextures {
    let t = std::time::Instant::now();
    let (r_alb, r_dat) = natural.unwrap_or_else(|| {
        synth_rock(
            &load(tex!("rock_07_diff_1k.jpg")),
            &load(tex!("rock_07_nor_gl_1k.jpg")),
            &load(tex!("rock_07_arm_1k.jpg")),
        )
    });
    let s_diff = load(tex!("sandstone_blocks_04_diff_1k.jpg"));
    let s_dat = pack_data(&load(tex!("sandstone_blocks_04_nor_gl_1k.jpg")), &load(tex!("sandstone_blocks_04_rough_1k.jpg")), &s_diff);
    let f_diff = load(tex!("forrest_ground_01_diff_1k.jpg"));
    let f_dat = pack_data(&load(tex!("forrest_ground_01_nor_gl_1k.jpg")), &load(tex!("forrest_ground_01_rough_1k.jpg")), &f_diff);
    crate::load_log::note(&format!("[rocktex] synthesised in {:?}", t.elapsed()));
    RockTextures { albedo: vec![r_alb, s_diff, f_diff], data: vec![r_dat, s_dat, f_dat] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blur_wrap_ref(v: &[f32], n: usize, r: i32) -> Vec<f32> {
        let mut tmp = vec![0.0f32; n * n];
        let mut out = vec![0.0f32; n * n];
        let w = (2 * r + 1) as f32;
        for y in 0..n {
            for x in 0..n {
                let mut s = 0.0;
                for d in -r..=r {
                    s += v[y * n + (x as i32 + d).rem_euclid(n as i32) as usize];
                }
                tmp[y * n + x] = s / w;
            }
        }
        for y in 0..n {
            for x in 0..n {
                let mut s = 0.0;
                for d in -r..=r {
                    s += tmp[(y as i32 + d).rem_euclid(n as i32) as usize * n + x];
                }
                out[y * n + x] = s / w;
            }
        }
        out
    }

    fn bilinear_ref(img: &RgbaImage, x: f32, y: f32) -> [f32; 4] {
        let (w, h) = (img.width() as i32, img.height() as i32);
        let x0 = x.floor();
        let y0 = y.floor();
        let (tx, ty) = (x - x0, y - y0);
        let mut out = [0.0f32; 4];
        for (dx, dy, wgt) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
            let px = (x0 as i32 + dx).clamp(0, w - 1) as u32;
            let py = (y0 as i32 + dy).clamp(0, h - 1) as u32;
            let p = img.get_pixel(px, py);
            for k in 0..4 {
                out[k] += p[k] as f32 * wgt;
            }
        }
        out
    }

    fn synth_rock_ref(diff: &RgbaImage, nor: &RgbaImage, arm: &RgbaImage) -> (RgbaImage, RgbaImage) {
        let n = SIZE as usize;
        const ISLANDS: [(u32, u32, u32, u32); 5] = [(45, 395, 265, 930), (360, 530, 555, 970), (690, 575, 860, 815), (675, 70, 795, 430), (370, 120, 530, 270)];
        let mask: Vec<bool> = arm
            .enumerate_pixels()
            .map(|(x, y, p)| p[0] > 110 && ISLANDS.iter().any(|(x0, y0, x1, y1)| x >= *x0 && x <= *x1 && y >= *y0 && y <= *y1))
            .collect();
        let inside = |x: f32, y: f32, r: f32| -> bool {
            for k in 0..24 {
                let a = k as f32 / 24.0 * std::f32::consts::TAU;
                for rr in [r * 0.5, r] {
                    let px = (x + a.cos() * rr).round() as i32;
                    let py = (y + a.sin() * rr).round() as i32;
                    if px < 0 || py < 0 || px >= n as i32 || py >= n as i32 || !mask[py as usize * n + px as usize] {
                        return false;
                    }
                }
            }
            mask[y as usize * n + x as usize]
        };
        let lum: Vec<f32> = diff.pixels().map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32 + 1.0).collect();
        let low = blur_wrap_ref(&lum, n, 28);
        let (mut msum, mut mcnt) = (0.0f32, 0.0f32);
        for (k, m) in mask.iter().enumerate() {
            if *m {
                msum += lum[k];
                mcnt += 1.0;
            }
        }
        let target = msum / mcnt.max(1.0);
        let mut flat = diff.clone();
        for (k, p) in flat.pixels_mut().enumerate() {
            let g = (target / low[k]).clamp(0.5, 2.2);
            for c in 0..3 {
                p[c] = (p[c] as f32 * g).clamp(0.0, 255.0) as u8;
            }
        }
        let diff = &flat;
        let mut acc = vec![[0.0f32; 6]; n * n];
        let mut alpha = vec![0.0f32; n * n];
        let mut rng = Rng::new(0x0C_4B07);
        let mut placed = 0;
        let mut tries = 0;
        while placed < 1100 && tries < 400_000 {
            tries += 1;
            let r = rng.range(40.0, 78.0);
            let sx = rng.range(r, SIZE as f32 - r);
            let sy = rng.range(r, SIZE as f32 - r);
            if !inside(sx, sy, r) {
                continue;
            }
            placed += 1;
            let th = rng.f() * std::f32::consts::TAU;
            let (s, c) = th.sin_cos();
            let dx0 = rng.f() * SIZE as f32;
            let dy0 = rng.f() * SIZE as f32;
            let ri = r.ceil() as i32;
            for oy in -ri..=ri {
                for ox in -ri..=ri {
                    let d = ((ox * ox + oy * oy) as f32).sqrt();
                    if d > r {
                        continue;
                    }
                    let a = 1.0 - crate::noise::smoothstep(r * 0.55, r, d);
                    let (fx, fy) = (ox as f32, oy as f32);
                    let qx = sx + c * fx + s * fy;
                    let qy = sy - s * fx + c * fy;
                    let col = bilinear_ref(diff, qx, qy);
                    let nm = bilinear_ref(nor, qx, qy);
                    let am = bilinear_ref(arm, qx, qy);
                    let nx = nm[0] / 127.5 - 1.0;
                    let ny = -(nm[1] / 127.5 - 1.0);
                    let rx = c * nx - s * ny;
                    let ry = s * nx + c * ny;
                    let px = (dx0 as i32 + ox).rem_euclid(n as i32) as usize;
                    let py = (dy0 as i32 + oy).rem_euclid(n as i32) as usize;
                    let k = py * n + px;
                    let v = [col[0], col[1], col[2], rx, -ry, am[1]];
                    for (j, vv) in v.iter().enumerate() {
                        acc[k][j] = acc[k][j] * (1.0 - a) + vv * a;
                    }
                    alpha[k] = alpha[k] * (1.0 - a) + a;
                }
            }
        }
        let mut mean = [0.0f32; 6];
        let mut wsum = 0.0;
        for (v, a) in acc.iter().zip(alpha.iter()) {
            for j in 0..6 {
                mean[j] += v[j];
            }
            wsum += a;
        }
        for m in mean.iter_mut() {
            *m /= wsum.max(1.0);
        }
        let mut alb = RgbaImage::new(SIZE, SIZE);
        let mut dat = RgbaImage::new(SIZE, SIZE);
        let ao_map = {
            let lum: Vec<f32> = acc.iter().zip(alpha.iter()).map(|(v, a)| {
                let k = a.max(1e-3);
                (0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]) / k
            }).collect();
            blur_wrap_ref(&lum, n, 12)
                .iter()
                .zip(lum.iter())
                .map(|(b, l)| (1.0 + (l - b) / 255.0 * 1.6).clamp(0.45, 1.0))
                .collect::<Vec<f32>>()
        };
        for y in 0..n {
            for x in 0..n {
                let k = y * n + x;
                let a = alpha[k];
                let fill = 1.0 - a.min(1.0);
                let v: Vec<f32> = (0..6).map(|j| acc[k][j] + mean[j] * fill).collect();
                alb.put_pixel(x as u32, y as u32, Rgba([v[0].clamp(0.0, 255.0) as u8, v[1].clamp(0.0, 255.0) as u8, v[2].clamp(0.0, 255.0) as u8, 255]));
                let nx = v[3];
                let ny = v[4];
                let len = (nx * nx + ny * ny).sqrt().max(1.0);
                let rough = v[5] / 255.0;
                dat.put_pixel(
                    x as u32,
                    y as u32,
                    Rgba([
                        ((nx / len * 0.5 + 0.5) * 255.0) as u8,
                        ((ny / len * 0.5 + 0.5) * 255.0) as u8,
                        ((rough * 0.6 + 0.35).min(1.0) * 255.0) as u8,
                        (ao_map[k] * 255.0) as u8,
                    ]),
                );
            }
        }
        (alb, dat)
    }

    #[test]
    fn sliding_blur_and_synth_rock_match_reference() {
        let diff = load(tex!("rock_07_diff_1k.jpg"));
        let nor = load(tex!("rock_07_nor_gl_1k.jpg"));
        let arm = load(tex!("rock_07_arm_1k.jpg"));
        let small: Vec<f32> = (0..128 * 128).map(|i| ((i * 73) % 256) as f32).collect();
        let b_ref = blur_wrap_ref(&small, 128, 28);
        let b_new = blur_wrap(&small, 128, 28);
        let max_f = b_ref.iter().zip(&b_new).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_f < 1e-4, "blur_wrap drift {max_f}");

        let (ra, rd) = synth_rock_ref(&diff, &nor, &arm);
        let (na, nd) = synth_rock(&diff, &nor, &arm);
        let max_alb = ra.as_raw().iter().zip(na.as_raw()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let max_dat = rd.as_raw().iter().zip(nd.as_raw()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_alb <= 1 && max_dat <= 1, "synth_rock max diff alb={max_alb} dat={max_dat}");
    }

    #[test]
    fn rock_tile_png() {
        let t = super::build();
        assert_eq!(t.albedo.len(), super::LAYERS as usize);
        assert_eq!(t.data.len(), super::LAYERS as usize);
        let _ = std::fs::create_dir_all("/tmp/showcase_previews");
        t.albedo[0].save("/tmp/showcase_previews/rock_tile_albedo.png").unwrap();
        t.data[0].save("/tmp/showcase_previews/rock_tile_data.png").unwrap();
        // the tile has no large flat (dilation) regions: local contrast everywhere
        let m = super::mips(&t.albedo[0], true);
        assert_eq!(m.len(), 11);
    }
}
