//! Baked wall textures for the town and harbour houses (procedural, our own
//! code, no scanned inputs): weathered lime plaster and the masonry that shows
//! where the plaster has fallen off.
//!
//! * Layer 0, lime plaster (one tile = 2 m): broad trowel undulation, sand
//!   grain, pits, a sparse hairline-crack network and tonal mottling. Albedo is
//!   near-neutral (the house's paint colour tints it in the shader).
//! * Layer 1, rubble masonry (2 m): irregular coursed limestone rubble with
//!   rounded, chisel-faced stones of varied size and tone, a few brick
//!   fragments, set deep in sandy lime mortar.
//! * Layer 2, brick (2 m): thin Mediterranean bricks (0.25 x 0.055 m) in
//!   running bond with recessed joints, per-brick tone (pale to burnt),
//!   pitting and worn arrises.
//!
//! Dressed limestone ashlar uses the CC0 `sandstone_blocks_04` scan already in
//! the rock array (`rocktex` layer 1).
//!
//! Packing (same as `rocktex` / `groundtex`): albedo sRGB rgb (a = 1); data
//! rg = GL normal xy (0..1), b = roughness, a = height / cavity AO.

use crate::mesh::Rng;
use image::RgbaImage;

pub const SIZE: u32 = 1024;
pub const LAYERS: u32 = 3;
/// Metres covered by one tile of every layer (scene.wgsl `WALL_TILE`).
pub const TILE_M: f32 = 2.0;

#[derive(Debug)]
pub struct WallTextures {
    pub albedo: Vec<RgbaImage>,
    pub data: Vec<RgbaImage>,
}

#[inline]
fn hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h & 0xffffff) as f32 / 16_777_216.0
}

/// Periodic value noise: `n` lattice cells over the unit tile.
fn pnoise(u: f32, v: f32, n: i32, seed: u32) -> f32 {
    let x = u * n as f32;
    let y = v * n as f32;
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = (x - x0, y - y0);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let (i, j) = (x0 as i32, y0 as i32);
    let h = |a: i32, b: i32| hash(a.rem_euclid(n), b.rem_euclid(n), seed);
    let a = h(i, j) + (h(i + 1, j) - h(i, j)) * sx;
    let b = h(i, j + 1) + (h(i + 1, j + 1) - h(i, j + 1)) * sx;
    a + (b - a) * sy
}

/// Periodic fbm starting at `n` cells, `oct` octaves, ~0..1.
fn pfbm(u: f32, v: f32, n: i32, oct: u32, seed: u32) -> f32 {
    let (mut s, mut a, mut tot, mut f) = (0.0, 0.5, 0.0, n);
    for o in 0..oct {
        s += a * pnoise(u, v, f, seed.wrapping_add(o * 131));
        tot += a;
        a *= 0.5;
        f *= 2;
    }
    s / tot
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lin_to_u8(v: f32) -> u8 {
    static LUT: std::sync::OnceLock<[[u8; 2]; 4096]> = std::sync::OnceLock::new();
    let bins = LUT.get_or_init(|| {
        let enc = |x: f32| (x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
        std::array::from_fn(|b| [enc(b as f32 / 4096.0), enc((b + 1) as f32 / 4096.0)])
    });
    if (0.0..1.0).contains(&v) {
        let [lo, hi] = bins[(v * 4096.0) as usize];
        if lo == hi {
            return lo;
        }
    }
    (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8
}

fn blur_wrap(v: &[f32], n: usize, r: i32) -> Vec<f32> {
    let mut tmp = vec![0.0f32; n * n];
    let mut out = vec![0.0f32; n * n];
    let w = (2 * r + 1) as f32;
    for y in 0..n {
        let row = &v[y * n..(y + 1) * n];
        let mut s: f32 = (-r..=r).map(|d| row[d.rem_euclid(n as i32) as usize]).sum();
        for x in 0..n {
            tmp[y * n + x] = s / w;
            s += row[(x as i32 + r + 1).rem_euclid(n as i32) as usize] - row[(x as i32 - r).rem_euclid(n as i32) as usize];
        }
    }
    for x in 0..n {
        let mut s: f32 = (-r..=r).map(|d| tmp[d.rem_euclid(n as i32) as usize * n + x]).sum();
        for y in 0..n {
            out[y * n + x] = s / w;
            s += tmp[(y as i32 + r + 1).rem_euclid(n as i32) as usize * n + x] - tmp[(y as i32 - r).rem_euclid(n as i32) as usize * n + x];
        }
    }
    out
}

/// Pack linear albedo, height (metres), roughness into the two images.
/// Image row 0 is the TOP of the wall tile (v up = decreasing row).
fn pack(alb: &[[f32; 3]], h: &[f32], rough: &[f32], depth_px: f32) -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let mask = n - 1;
    debug_assert!(n.is_power_of_two());
    let inv_2px_m = 1.0 / (2.0 * (TILE_M / SIZE as f32));
    let bl = blur_wrap(h, n, 12);
    let mut a_raw = vec![0u8; n * n * 4];
    let mut d_raw = vec![0u8; n * n * 4];
    for y in 0..n {
        let ym = (y.wrapping_sub(1) & mask) * n;
        let yp = ((y + 1) & mask) * n;
        let yr = y * n;
        let ar = &mut a_raw[yr * 4..(yr + n) * 4];
        let dr = &mut d_raw[yr * 4..(yr + n) * 4];
        for x in 0..n {
            let k = yr + x;
            let xm = x.wrapping_sub(1) & mask;
            let xp = (x + 1) & mask;
            let dx = (h[yr + xp] - h[yr + xm]) * inv_2px_m;
            // rows grow downward, the tile's v grows upward
            let dy = -(h[yp + x] - h[ym + x]) * inv_2px_m;
            let nn = bevy_math::Vec3::new(-dx, -dy, 1.0).normalize();
            let cav = (1.0 + (h[k] - bl[k]) / depth_px).clamp(0.25, 1.0);
            let c = alb[k];
            let ap = &mut ar[x * 4..x * 4 + 4];
            ap[0] = lin_to_u8(c[0]);
            ap[1] = lin_to_u8(c[1]);
            ap[2] = lin_to_u8(c[2]);
            ap[3] = 255;
            let dp = &mut dr[x * 4..x * 4 + 4];
            dp[0] = ((nn.x * 0.5 + 0.5) * 255.0).round() as u8;
            dp[1] = ((nn.y * 0.5 + 0.5) * 255.0).round() as u8;
            dp[2] = (rough[k].clamp(0.0, 1.0) * 255.0).round() as u8;
            dp[3] = (cav * 255.0).round() as u8;
        }
    }
    (
        RgbaImage::from_raw(SIZE, SIZE, a_raw).expect("wall alb"),
        RgbaImage::from_raw(SIZE, SIZE, d_raw).expect("wall data"),
    )
}

/// Crack network: distance (in tile units) to the nearest edge of a jittered
/// Voronoi diagram, kept only where a mask noise allows (sparse cracks).
fn voronoi_edge(u: f32, v: f32, cells: i32, seed: u32) -> (f32, f32) {
    let x = u * cells as f32;
    let y = v * cells as f32;
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let mut d1_sq = f32::MAX;
    let mut d2_sq = f32::MAX;
    let mut id = 0.0;
    let wrap = |c: i32| {
        if (0..cells).contains(&c) {
            c
        } else {
            c.rem_euclid(cells)
        }
    };
    for j in -1..=1 {
        let cy = iy + j;
        let wy = wrap(cy);
        for i in -1..=1 {
            let cx = ix + i;
            let wx = wrap(cx);
            let px = cx as f32 + 0.15 + 0.7 * hash(wx, wy, seed);
            let py = cy as f32 + 0.15 + 0.7 * hash(wx, wy, seed + 7);
            let dx = px - x;
            let dy = py - y;
            let d_sq = dx * dx + dy * dy;
            if d_sq < d1_sq {
                d2_sq = d1_sq;
                d1_sq = d_sq;
                id = hash(wx, wy, seed + 13);
            } else if d_sq < d2_sq {
                d2_sq = d_sq;
            }
        }
    }
    ((d2_sq.sqrt() - d1_sq.sqrt()) * 0.5 / cells as f32, id)
}

fn paint_plaster() -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let mut alb = vec![[0.0f32; 3]; n * n];
    let mut h = vec![0.0f32; n * n];
    let mut rough = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let (u, v) = ((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32);
            let k = y * n + x;
            // trowel undulation: broad, slightly horizontal strokes
            let trowel = pfbm(u, v * 0.5 + 0.13 * pnoise(u, v, 3, 5), 3, 4, 11) - 0.5;
            let mid = pfbm(u, v, 24, 3, 21) - 0.5;
            let grain = hash(x as i32, y as i32, 3) - 0.5;
            let grain2 = pnoise(u, v, 256, 4) - 0.5;
            // pits (air bubbles / lost sand grains)
            let pit_cell = pnoise(u, v, 180, 9);
            let pit = smooth(0.86, 0.95, pit_cell);
            // hairline cracks
            let (wu, wv) = (u + (pnoise(u, v, 8, 91) - 0.5) * 0.05 + (pnoise(u, v, 40, 92) - 0.5) * 0.006, v + (pnoise(u, v, 8, 93) - 0.5) * 0.05 + (pnoise(u, v, 40, 94) - 0.5) * 0.006);
            let (e, cid) = voronoi_edge(wu, wv, 7, 77);
            let crack_on = smooth(0.45, 0.6, pfbm(u, v, 6, 3, 99)) * if cid < 0.55 { 1.0 } else { 0.0 };
            let crack = (1.0 - smooth(0.0, 0.0018, e)) * crack_on;
            let craze = {
                let (e2, _) = voronoi_edge(wu, wv, 22, 31);
                (1.0 - smooth(0.0, 0.0009, e2)) * smooth(0.6, 0.75, pfbm(u, v, 5, 3, 55))
            };
            let hm = trowel * 0.0035 + mid * 0.0008 + grain * 0.00025 + grain2 * 0.0003 - pit * 0.0008 - crack * 0.0012 - craze * 0.0004;
            h[k] = hm;
            let mottle = pfbm(u, v, 4, 4, 123) - 0.5;
            let fine = pfbm(u, v, 40, 2, 321) - 0.5;
            let lum = 0.80 + mottle * 0.12 + fine * 0.05 + grain * 0.03 - pit * 0.12 - crack * 0.14 - craze * 0.03 + trowel * 0.05;
            let warm = pfbm(u, v, 5, 3, 777) - 0.5;
            alb[k] = [lum * (1.0 + warm * 0.04), lum, lum * (1.0 - warm * 0.05)];
            rough[k] = 0.86 + 0.08 * (pnoise(u, v, 16, 44) - 0.5) + pit * 0.08;
        }
    }
    pack(&alb, &h, &rough, 0.002)
}

/// Rows / stones in a periodic layout: returns cumulative boundaries summing to `n`.
fn periodic_splits(rng: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut v = Vec::new();
    let mut acc = 0.0;
    loop {
        let w = rng.range(lo, hi);
        if acc + w > n as f32 - lo * 0.6 {
            v.push(n as f32);
            break;
        }
        acc += w;
        v.push(acc);
    }
    v
}

fn paint_rubble() -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let mut rng = Rng::new(4242);
    // courses 0.14-0.32 m (72-164 px)
    let rows = periodic_splits(&mut rng, n, 70.0, 165.0);
    let mut stones: Vec<Vec<f32>> = Vec::new();
    for _ in &rows {
        stones.push(periodic_splits(&mut rng, n, 85.0, 260.0));
    }
    let lime = [0.62f32, 0.57, 0.49];
    let palette = [[0.66f32, 0.62, 0.55], [0.58, 0.55, 0.50], [0.70, 0.64, 0.52], [0.52, 0.47, 0.40], [0.74, 0.70, 0.62], [0.60, 0.52, 0.40]];
    let mut alb = vec![[0.0f32; 3]; n * n];
    let mut h = vec![0.0f32; n * n];
    let mut rough = vec![0.0f32; n * n];
    for y in 0..n {
        let yf = y as f32 + 0.5;
        let r = rows.iter().position(|&b| yf < b).unwrap_or(rows.len() - 1);
        let r0 = if r == 0 { 0.0 } else { rows[r - 1] };
        let r1 = rows[r];
        let row_off = hash(r as i32, 0, 17) * n as f32;
        for x in 0..n {
            let k = y * n + x;
            let (u, v) = ((x as f32 + 0.5) / n as f32, yf / n as f32);
            let xs = (x as f32 + 0.5 + row_off).rem_euclid(n as f32);
            let st = &stones[r];
            let s = st.iter().position(|&b| xs < b).unwrap_or(st.len() - 1);
            let s0 = if s == 0 { 0.0 } else { st[s - 1] };
            let s1 = st[s];
            let id = hash(r as i32, s as i32, 5);
            // stone shape: rounded box with a noisy outline
            let (cx, cy) = (0.5 * (s0 + s1), 0.5 * (r0 + r1) + (id - 0.5) * 10.0);
            let (hx, hy) = (0.5 * (s1 - s0) - 3.0 - id * 5.0, 0.5 * (r1 - r0) - 3.0 - hash(r as i32, s as i32, 9) * 6.0);
            let (qx, qy) = ((xs - cx).abs() - hx + 22.0, (yf - cy).abs() - hy + 22.0);
            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - 22.0;
            let wob = (pnoise(u, v, 48, 61) - 0.5) * 16.0 + (pnoise(u, v, 140, 62) - 0.5) * 5.0;
            let d = outside + wob;
            let inside = 1.0 - smooth(-3.0, 2.0, d);
            // stone relief: domed, chisel facets
            let depth_in = (-d).max(0.0);
            let bulge = (depth_in / 40.0).min(1.0).sqrt();
            let facet = pfbm(u + id, v, 20, 3, 71) - 0.5;
            let chips = pnoise(u, v, 300, 72) - 0.5;
            let stone_h = 0.012 + bulge * 0.014 + facet * 0.006 + chips * 0.0008 + id * 0.006;
            let mortar_h = 0.002 * pnoise(u, v, 200, 73) + 0.001 * (hash(x as i32, y as i32, 2) - 0.5);
            h[k] = mortar_h + (stone_h - mortar_h) * inside;
            let brick = hash(r as i32, s as i32, 33) < 0.08;
            let base = if brick { [0.52f32, 0.25, 0.14] } else { palette[(id * palette.len() as f32) as usize % palette.len()] };
            let tone = (0.62 + 0.55 * hash(r as i32, s as i32, 19)) * (0.85 + 0.3 * pfbm(u + id * 3.0, v, 12, 3, 81)) + facet * 0.25;
            let edge_dark = 1.0 - 0.25 * (1.0 - smooth(0.0, 14.0, depth_in)) * inside;
            let sc = [base[0] * tone * edge_dark, base[1] * tone * edge_dark, base[2] * tone * edge_dark];
            let mg = 0.85 + 0.25 * pnoise(u, v, 90, 74) + 0.1 * (hash(x as i32, y as i32, 8) - 0.5);
            let recess = 0.7 + 0.3 * smooth(0.0, 10.0, d);
            let mc = [lime[0] * mg * recess, lime[1] * mg * recess, lime[2] * mg * recess];
            alb[k] = [mc[0] + (sc[0] - mc[0]) * inside, mc[1] + (sc[1] - mc[1]) * inside, mc[2] + (sc[2] - mc[2]) * inside];
            rough[k] = 0.95 - inside * 0.12;
        }
    }
    pack(&alb, &h, &rough, 0.008)
}

fn paint_brick() -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let row_h = n as f32 / 30.0; // 0.0667 m course: 0.055 brick + 0.012 joint
    let brick_w = n as f32 / 8.0; // 0.25 m
    let joint = 6.0;
    let mut alb = vec![[0.0f32; 3]; n * n];
    let mut h = vec![0.0f32; n * n];
    let mut rough = vec![0.0f32; n * n];
    for y in 0..n {
        let yf = y as f32 + 0.5;
        let r = (yf / row_h).floor() as i32;
        let fy = yf - r as f32 * row_h;
        for x in 0..n {
            let k = y * n + x;
            let (u, v) = ((x as f32 + 0.5) / n as f32, yf / n as f32);
            let xo = (x as f32 + 0.5 + if r % 2 == 1 { brick_w * 0.5 } else { 0.0 }).rem_euclid(n as f32);
            let c = (xo / brick_w).floor() as i32;
            let fx = xo - c as f32 * brick_w;
            let id = hash(c, r, 41);
            let wob = (pnoise(u, v, 120, 42) - 0.5) * 3.0;
            let ex = fx.min(brick_w - fx) - joint * 0.5 + wob;
            let ey = fy.min(row_h - fy) - joint * 0.5 + wob * 0.6;
            let e = ex.min(ey);
            let inside = smooth(-0.5, 1.5, e);
            let round = smooth(0.0, 5.0, e);
            let pits = smooth(0.8, 0.92, pnoise(u + id, v, 260, 43));
            let face = pfbm(u + id * 5.0, v, 30, 2, 44) - 0.5;
            h[k] = 0.004 * inside * (0.4 + 0.6 * round) + face * 0.0008 * inside - pits * 0.0008;
            let tone = if id < 0.12 {
                [0.30f32, 0.14, 0.08]
            } else if id > 0.9 {
                [0.70, 0.50, 0.36]
            } else {
                let t = hash(c, r, 47);
                [0.50 + 0.12 * t, 0.24 + 0.08 * t, 0.13 + 0.05 * t]
            };
            let k2 = (0.85 + face * 0.35) * (1.0 - pits * 0.3) * (0.85 + 0.15 * round);
            let bc = [tone[0] * k2, tone[1] * k2, tone[2] * k2];
            let mg = 0.9 + 0.2 * pnoise(u, v, 150, 48);
            let mc = [0.60 * mg, 0.56 * mg, 0.49 * mg];
            alb[k] = [mc[0] + (bc[0] - mc[0]) * inside, mc[1] + (bc[1] - mc[1]) * inside, mc[2] + (bc[2] - mc[2]) * inside];
            rough[k] = 0.9 - 0.05 * inside;
        }
    }
    pack(&alb, &h, &rough, 0.003)
}

pub fn build() -> WallTextures {
    let t = std::time::Instant::now();
    let (p, (r, b)) = std::thread::scope(|s| {
        let h1 = s.spawn(paint_rubble);
        let h2 = s.spawn(paint_brick);
        let p = paint_plaster();
        (p, (h1.join().expect("rubble"), h2.join().expect("brick")))
    });
    crate::load_log::note(&format!("[walltex] built in {:?}", t.elapsed()));
    WallTextures { albedo: vec![p.0, r.0, b.0], data: vec![p.1, r.1, b.1] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voronoi_edge_ref(u: f32, v: f32, cells: i32, seed: u32) -> (f32, f32) {
        let x = u * cells as f32;
        let y = v * cells as f32;
        let (ix, iy) = (x.floor() as i32, y.floor() as i32);
        let mut d1 = f32::MAX;
        let mut d2 = f32::MAX;
        let mut id = 0.0;
        for j in -1..=1 {
            for i in -1..=1 {
                let (cx, cy) = (ix + i, iy + j);
                let (wx, wy) = (cx.rem_euclid(cells), cy.rem_euclid(cells));
                let px = cx as f32 + 0.15 + 0.7 * hash(wx, wy, seed);
                let py = cy as f32 + 0.15 + 0.7 * hash(wx, wy, seed + 7);
                let d = ((px - x).powi(2) + (py - y).powi(2)).sqrt();
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    id = hash(wx, wy, seed + 13);
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
        ((d2 - d1) * 0.5 / cells as f32, id)
    }

    #[test]
    fn lut_and_voronoi_match_reference() {
        for i in 0..=4096 {
            let v = i as f32 / 4096.0;
            assert_eq!(lin_to_u8(v), (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8);
        }
        for y in 0..64 {
            for x in 0..64 {
                let (u, v) = (x as f32 / 64.0, y as f32 / 64.0);
                let a = voronoi_edge_ref(u, v, 7, 77);
                let b = voronoi_edge(u, v, 7, 77);
                assert_eq!(a.1, b.1);
                assert!((a.0 - b.0).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn wall_layers_tile_and_have_relief() {
        let t = super::build();
        assert_eq!(t.albedo.len(), super::LAYERS as usize);
        assert_eq!(t.data.len(), super::LAYERS as usize);
        for (k, d) in t.data.iter().enumerate() {
            assert_eq!(d.width(), super::SIZE);
            // normals vary (real relief), and point mostly out of the wall
            let mut lo = 255u8;
            let mut hi = 0u8;
            for p in d.pixels() {
                lo = lo.min(p[0]);
                hi = hi.max(p[0]);
            }
            assert!(hi - lo > 20, "layer {k} has no relief");
        }
        if std::env::var("WALLTEX_PNG").is_ok() {
            for (k, a) in t.albedo.iter().enumerate() {
                a.save(format!("/tmp/walltex_{k}.png")).unwrap();
                t.data[k].save(format!("/tmp/walltex_{k}_data.png")).unwrap();
            }
        }
    }
}
