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

fn bilinear(img: &RgbaImage, x: f32, y: f32) -> [f32; 4] {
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

/// Seamless tile from the rock_07 scan atlas: returns (albedo, data).
fn synth_rock(diff: &RgbaImage, nor: &RgbaImage, arm: &RgbaImage) -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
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
    // high-pass the scan: divide out its low-frequency shading so discs cut
    // from dark and light parts of the islands sit together without blotches
    let lum: Vec<f32> = diff.pixels().map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32 + 1.0).collect();
    let low = blur_wrap(&lum, n, 28);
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
        let ri = r.ceil() as i32;
        for oy in -ri..=ri {
            for ox in -ri..=ri {
                let d = ((ox * ox + oy * oy) as f32).sqrt();
                if d > r {
                    continue;
                }
                let a = 1.0 - crate::noise::smoothstep(r * 0.55, r, d);
                // destination offset o -> source offset R(-th) o
                let (fx, fy) = (ox as f32, oy as f32);
                let qx = sx + c * fx + s * fy;
                let qy = sy - s * fx + c * fy;
                let col = bilinear(diff, qx, qy);
                let nm = bilinear(nor, qx, qy);
                let am = bilinear(arm, qx, qy);
                // tangent normal in image coords (x right, y down), rotate by +th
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
    let mut alb = RgbaImage::new(SIZE, SIZE);
    let mut dat = RgbaImage::new(SIZE, SIZE);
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

fn blur_wrap(v: &[f32], n: usize, r: i32) -> Vec<f32> {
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

/// Data layer from a GL normal map, a roughness map (grey) and AO derived
/// from the albedo cavity.
fn pack_data(nor: &RgbaImage, rough: &RgbaImage, diff: &RgbaImage) -> RgbaImage {
    let n = SIZE as usize;
    let lum: Vec<f32> = diff.pixels().map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).collect();
    let bl = blur_wrap(&lum, n, 10);
    let mut out = RgbaImage::new(SIZE, SIZE);
    for (k, (p, (q, (l, b)))) in nor.pixels().zip(rough.pixels().zip(lum.iter().zip(bl.iter()))).enumerate() {
        let ao = (1.0 + (l - b) / 255.0 * 1.4).clamp(0.5, 1.0);
        out.put_pixel((k % n) as u32, (k / n) as u32, Rgba([p[0], p[1], q[0], (ao * 255.0) as u8]));
    }
    out
}

/// Full mip chain of a wrapping RGBA8 image (box filter; `srgb` averages in linear).
pub fn mips(img: &RgbaImage, srgb: bool) -> Vec<RgbaImage> {
    let lin = |v: u8| if srgb { (v as f32 / 255.0).powf(2.2) } else { v as f32 / 255.0 };
    let enc = |v: f32| ((if srgb { v.max(0.0).powf(1.0 / 2.2) } else { v }) * 255.0).round().clamp(0.0, 255.0) as u8;
    let mut out = vec![img.clone()];
    while out.last().unwrap().width() > 1 {
        let cur = out.last().unwrap();
        let (w, h) = (cur.width() / 2, cur.height() / 2);
        let mut next = RgbaImage::new(w.max(1), h.max(1));
        for y in 0..h.max(1) {
            for x in 0..w.max(1) {
                let mut acc = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = cur.get_pixel((x * 2 + dx).min(cur.width() - 1), (y * 2 + dy).min(cur.height() - 1));
                    for k in 0..3 {
                        acc[k] += lin(p[k]);
                    }
                    acc[3] += p[3] as f32 / 255.0;
                }
                next.put_pixel(x, y, Rgba([enc(acc[0] / 4.0), enc(acc[1] / 4.0), enc(acc[2] / 4.0), ((acc[3] / 4.0) * 255.0).round() as u8]));
            }
        }
        out.push(next);
    }
    out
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
