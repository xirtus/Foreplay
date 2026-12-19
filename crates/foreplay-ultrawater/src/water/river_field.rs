//! Port of `src/water/riverField.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! the static free-surface flow of the lower river on a 25 cm grid
//! (256 x 512 texels from x = -32, z = -8). Channels: metres/second in world
//! XZ, signed clearance to the bed's zero contour in metres, and normalised
//! mixing intensity. Stored in an `f32` array like the JS `Float32Array`, so
//! every write rounds exactly where upstream's does.
#![allow(clippy::needless_range_loop)]

use crate::scene::terrain::js::smooth;
use crate::scene::terrain::rocks::ShoreRock;

/// Field width (`W`).
pub const W: usize = 256;
/// Field height (`H`).
pub const H: usize = 512;
const STEP: f64 = 0.25;
const LIMIT: f64 = 8.0;
const X0: f64 = -32.0 + STEP / 2.0;
const Z0: f64 = -8.0 + STEP / 2.0;

/// `clamp(x, lo, hi)` = `Math.max(lo, Math.min(hi, x))`.
fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    crate::scene::terrain::js::max(lo, crate::scene::terrain::js::min(hi, x))
}

/// `banks(heightAt)`: signed distance (m) to the zero contour of the bed,
/// positive in water. Interpolated seeds, then four eikonal sweeps.
fn banks(height_at: &dyn Fn(f64, f64) -> f64) -> Vec<f32> {
    let mut bed = vec![0.0f32; W * H];
    let mut dist = vec![LIMIT as f32; W * H];
    let crossing = |bed: &[f32], dist: &mut [f32], a: usize, b: usize| {
        if (bed[a] < 0.0) == (bed[b] < 0.0) {
            return;
        }
        let (ba, bb) = (bed[a] as f64, bed[b] as f64);
        let t = ba / (ba - bb);
        dist[a] = (dist[a] as f64).min(STEP * t) as f32;
        dist[b] = (dist[b] as f64).min(STEP * (1.0 - t)) as f32;
    };
    for j in 0..H {
        for i in 0..W {
            let k = j * W + i;
            bed[k] = height_at(X0 + i as f64 * STEP, Z0 + j as f64 * STEP) as f32;
            if i > 0 {
                crossing(&bed, &mut dist, k, k - 1);
            }
            if j > 0 {
                crossing(&bed, &mut dist, k, k - W);
            }
        }
    }
    for sweep in 0..4 {
        let di: isize = if sweep & 1 != 0 { -1 } else { 1 };
        let dj: isize = if sweep & 2 != 0 { -1 } else { 1 };
        let mut j: isize = if dj > 0 { 0 } else { H as isize - 1 };
        while j >= 0 && j < H as isize {
            let mut i: isize = if di > 0 { 0 } else { W as isize - 1 };
            while i >= 0 && i < W as isize {
                let (iu, ju) = (i as usize, j as usize);
                let k = ju * W + iu;
                let x = (if iu > 0 { dist[k - 1] as f64 } else { LIMIT }).min(if iu + 1 < W { dist[k + 1] as f64 } else { LIMIT });
                let z = (if ju > 0 { dist[k - W] as f64 } else { LIMIT }).min(if ju + 1 < H { dist[k + W] as f64 } else { LIMIT });
                let d = (x - z).abs();
                let next = if d >= STEP { x.min(z) + STEP } else { (x + z + (2.0 * STEP * STEP - d * d).sqrt()) / 2.0 };
                dist[k] = (dist[k] as f64).min(next) as f32;
                i += di;
            }
            j += dj;
        }
    }
    for k in 0..dist.len() {
        if bed[k] >= 0.0 {
            dist[k] = -dist[k];
        }
    }
    dist
}

/// `obstacle(field, x, z, r, slope, speed)`: potential flow around a
/// cylinder, a sheltered converging wake and two lee eddies.
fn obstacle(field: &mut [f32], x: f64, z: f64, r: f64, slope: f64, speed: f64) {
    let fz = 1.0 / (1.0 + slope * slope).sqrt();
    let fx = slope * fz;
    let reach = (6.0 * r + 1.0).min(12.0);
    let range = r + LIMIT.max(reach).max(3.0 * r);
    let x0 = ((x - range - X0) / STEP).ceil().max(0.0) as isize;
    let x1 = ((x + range - X0) / STEP).floor().min((W - 1) as f64) as isize;
    let z0 = ((z - range - Z0) / STEP).ceil().max(0.0) as isize;
    let z1 = ((z + range - Z0) / STEP).floor().min((H - 1) as f64) as isize;
    for j in z0..=z1 {
        for i in x0..=x1 {
            let k = 4 * (j as usize * W + i as usize);
            let dx = X0 + i as f64 * STEP - x;
            let dz = Z0 + j as f64 * STEP - z;
            let length = (dx * dx + dz * dz).sqrt();
            let gap = length - r;
            field[k + 2] = (-LIMIT).max((field[k + 2] as f64).min(gap)) as f32;
            if field[k + 2] <= 0.0 {
                continue;
            }
            let along = dx * fx + dz * fz;
            let across = dx * fz - dz * fx;
            let behind = (along - r).max(0.0);
            let spread = r * 1.15 + 0.13 * behind;
            let wake = smooth(0.4 * r, r, along) * (1.0 - smooth(0.0, spread, across.abs())) * (1.0 - smooth(0.15 * reach, reach, behind));
            let q = r / length;
            let dipole = q * q * (1.0 - smooth(r, 3.0 * r, gap));
            let radial = 2.0 * along * dipole / (length * length);
            let mut forward = dipole - 0.86 * wake * (1.0 - dipole);
            let mut inward = -0.52 * (across / spread) * wake;
            if r >= STEP && behind < 2.0 * r && across.abs() < r {
                let u = behind / r - 1.0;
                let v = across / r;
                let a = 1.0 - u * u;
                let b = 1.0 - v * v;
                forward -= 0.21 * a * a * b * (1.0 - 5.0 * v * v);
                inward -= 0.84 * u * v * a * b * b;
            }
            field[k] = (field[k] as f64 + speed * (fx * forward - dx * radial + fz * inward)) as f32;
            field[k + 1] = (field[k + 1] as f64 + speed * (fz * forward - dz * radial - fx * inward)) as f32;
            let contact = 1.0 - smooth(0.0, 0.25 + 0.9 * r, gap);
            let shear = 4.0 * wake * (1.0 - wake);
            field[k + 3] = (field[k + 3] as f64).max(0.82 * contact).max(0.55 * wake + 0.25 * shear) as f32;
        }
    }
}

/// `bakeRiverField(heightAt, riverCenter, riverHalfWidth, rocks)`: 256 x 512
/// RGBA texels (row-major, z rows), ready for `f32ToF16Array`.
pub fn bake_river_field(height_at: &dyn Fn(f64, f64) -> f64, river_center: fn(f64) -> f64, river_half_width: fn(f64) -> f64, rocks: &[ShoreRock]) -> Vec<f32> {
    let mut field = vec![0.0f32; W * H * 4];
    let bank = banks(height_at);
    let slope_at = |f: fn(f64) -> f64, z: f64| (f(z + 1.0) - f(z - 1.0)) * 0.5;
    let speed_at = |width: f64| 1.5 * (8.0 / clamp(width, 6.0, 16.0)).sqrt();
    for j in 0..H {
        let z = Z0 + j as f64 * STEP;
        let width = river_half_width(z);
        let center = river_center(z);
        let turn = slope_at(river_center, z);
        let spread = slope_at(river_half_width, z);
        let speed = speed_at(width);
        for i in 0..W {
            let k = j * W + i;
            let p = 4 * k;
            let clearance = bank[k] as f64;
            field[p + 2] = bank[k];
            if clearance <= 0.0 {
                continue;
            }
            let dx = X0 + i as f64 * STEP - center;
            let slope = turn + spread * clamp(dx / width, -1.0, 1.0);
            let forward = speed / (1.0 + slope * slope).sqrt();
            let (a, b) = (dx / 8.0, (z - 3.6) / 9.0);
            let chute = 1.0 - smooth(0.0, 1.0, a * a + b * b);
            field[p] = (forward * slope + 0.17 * dx * chute) as f32;
            field[p + 1] = (forward + 0.62 * chute) as f32;
            field[p + 3] = (0.06 + 0.29 * (1.0 - smooth(0.0, 1.8, clearance))).max(0.97 * chute) as f32;
        }
    }
    for rock in rocks {
        if rock.r > 0.0 {
            obstacle(&mut field, rock.x, rock.z, rock.r, slope_at(river_center, rock.z), speed_at(river_half_width(rock.z)));
        }
    }
    // Project against the closest actual contour after superposing flows.
    for j in 0..H {
        for i in 0..W {
            let k = j * W + i;
            let p = 4 * k;
            let gap = field[p + 2] as f64;
            if gap <= 0.0 {
                field[p] = 0.0;
                field[p + 1] = 0.0;
                field[p + 3] = 0.0;
                continue;
            }
            let mut vx = field[p] as f64;
            let mut vz = field[p + 1] as f64;
            if gap < 0.8 {
                let d = p + 2;
                let nx = (field[d + if i + 1 < W { 4 } else { 0 }] as f64 - field[d - if i > 0 { 4 } else { 0 }] as f64) / (2.0 * STEP);
                let nz = (field[d + if j + 1 < H { W * 4 } else { 0 }] as f64 - field[d - if j > 0 { W * 4 } else { 0 }] as f64) / (2.0 * STEP);
                let vn = (vx * nx + vz * nz) * (1.0 - smooth(0.0, 0.8, gap)) / (nx * nx + nz * nz).max(1.0);
                vx -= nx * vn;
                vz -= nz * vn;
            }
            let friction = (0.17 + 0.83 * smooth(0.0, 2.7, bank[k] as f64)) * smooth(0.0, 0.15, gap);
            let limit = 2.35 / 2.35f64.max((vx * vx + vz * vz).sqrt());
            field[p] = (vx * friction * limit) as f32;
            field[p + 1] = (vz * friction * limit) as f32;
        }
    }
    field
}
