//! Port of `src/water/shoreMap.js` (+ `shoreMap.worker.js`): the pure CPU
//! shore baker. Felzenszwalb EDT -> blurred signed distance, eikonal wave
//! travel time (fast sweeping), front direction + curvature, ray-tube
//! shoaling and surf shelter, uploaded as filterable half-float textures.
//!
//! Precision follows the JS exactly: arrays that are `Float32Array` upstream
//! are `Vec<f32>` here, every expression is evaluated in `f64` (JS numbers)
//! and rounded to `f32` only where upstream stores into a `Float32Array`.
//! Parity with the upstream bake is checked in `tests/shore.rs`.

// Index loops and min/max chains mirror the JS line by line (and keep its
// NaN behaviour, which `clamp` would not).
#![allow(clippy::manual_clamp, clippy::needless_range_loop)]

use crate::water::coastal_memory::{self, ContactTile, Footprint};

const INF: f64 = 1e20;

/// `edt1d(f, n, d, v, z)`: 1D squared distance transform of sampled function f.
fn edt1d(f: &[f64], n: usize, d: &mut [f64], v: &mut [i32], z: &mut [f64]) {
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for q in 1..n {
        let qf = q as f64;
        let mut vk = v[k] as usize;
        let mut s = (f[q] + qf * qf - (f[vk] + (vk * vk) as f64)) / (2.0 * qf - 2.0 * vk as f64);
        while s <= z[k] {
            k -= 1;
            vk = v[k] as usize;
            s = (f[q] + qf * qf - (f[vk] + (vk * vk) as f64)) / (2.0 * qf - 2.0 * vk as f64);
        }
        k += 1;
        v[k] = q as i32;
        z[k] = s;
        z[k + 1] = INF;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let vk = v[k] as usize;
        let dq = q as f64 - vk as f64;
        d[q] = dq * dq + f[vk];
    }
}

/// `edt2d(mask, size)`: squared Euclidean distance (in texels) to the nearest set cell.
fn edt2d(mask: &[u8], size: usize) -> Vec<f64> {
    let mut out: Vec<f64> = mask.iter().map(|&m| if m != 0 { 0.0 } else { INF }).collect();
    let mut f = vec![0.0f64; size];
    let mut d = vec![0.0f64; size];
    let mut v = vec![0i32; size];
    let mut z = vec![0.0f64; size + 1];
    for x in 0..size {
        for y in 0..size {
            f[y] = out[y * size + x];
        }
        edt1d(&f, size, &mut d, &mut v, &mut z);
        for y in 0..size {
            out[y * size + x] = d[y];
        }
    }
    for y in 0..size {
        f.copy_from_slice(&out[y * size..(y + 1) * size]);
        edt1d(&f, size, &mut d, &mut v, &mut z);
        out[y * size..(y + 1) * size].copy_from_slice(&d);
    }
    out
}

#[inline]
fn clampi(x: isize, hi: isize) -> usize {
    (if x < 0 { 0 } else if x > hi { hi } else { x }) as usize
}

/// `boxBlur(src, size, r)`: separable running-sum box filter, clamped edges.
pub(crate) fn box_blur(src: &[f32], size: usize, r: isize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; src.len()];
    let mut dst = vec![0.0f32; src.len()];
    let w = (2 * r + 1) as f64;
    let hi = size as isize - 1;
    for y in 0..size {
        let o = y * size;
        let mut s = 0.0f64;
        for i in -r..=r {
            s += src[o + clampi(i, hi)] as f64;
        }
        for x in 0..size as isize {
            tmp[o + x as usize] = (s / w) as f32;
            s += src[o + clampi(x + r + 1, hi)] as f64 - src[o + clampi(x - r, hi)] as f64;
        }
    }
    for x in 0..size {
        let mut s = 0.0f64;
        for i in -r..=r {
            s += tmp[clampi(i, hi) * size + x] as f64;
        }
        for y in 0..size as isize {
            dst[y as usize * size + x] = (s / w) as f32;
            s += tmp[clampi(y + r + 1, hi) * size + x] as f64 - tmp[clampi(y - r, hi) * size + x] as f64;
        }
    }
    dst
}

const GRAV: f64 = 9.81;
const DMIN: f64 = 0.3;
const DMAX: f64 = 14.0;
const ISLET: usize = 64;
const RAY_L: f64 = 50.0;
const RAY_STEP: f64 = 3.0;
const RAY_BAND: f64 = 300.0;
const KAPPA_MAX: f64 = 1.0 / 25.0;

/// `wetMask(sea, size)`: sea plus every dry islet smaller than `ISLET` cells.
fn wet_mask(sea: &[u8], size: usize) -> Vec<u8> {
    let n = size * size;
    let mut wet = sea.to_vec();
    let mut seen = vec![0u8; n];
    let mut stack = vec![0usize; n];
    let mut comp = vec![0usize; n];
    for s in 0..n {
        if sea[s] != 0 || seen[s] != 0 {
            continue;
        }
        let (mut top, mut cnt) = (0usize, 0usize);
        stack[top] = s;
        top += 1;
        seen[s] = 1;
        while top > 0 {
            top -= 1;
            let k = stack[top];
            let i = k % size;
            comp[cnt] = k;
            cnt += 1;
            let mut push = |q: usize| {
                if sea[q] == 0 && seen[q] == 0 {
                    seen[q] = 1;
                    stack[top] = q;
                    top += 1;
                }
            };
            if i > 0 { push(k - 1); }
            if i < size - 1 { push(k + 1); }
            if k >= size { push(k - size); }
            if k < n - size { push(k + size); }
        }
        if cnt < ISLET {
            for &q in &comp[..cnt] {
                wet[q] = 1;
            }
        }
    }
    wet
}

/// `speeds(height, c, slow, texel)`: shallow-water celerity and slowness per texel.
fn speeds(height: &[f32], c: &mut [f32], slow: &mut [f64], texel: f64) {
    for k in 0..c.len() {
        c[k] = (GRAV * DMAX.min(DMIN.max(-(height[k] as f64)))).sqrt() as f32;
        slow[k] = texel / c[k] as f64;
    }
}

/// `seed(T, open, height, wet, slow, size)`: sub-texel arrival times at the wet/dry contour.
fn seed(t: &mut [f64], open: &mut [u8], height: &[f32], wet: &[u8], slow: &[f64], size: usize) {
    let w = size + 2;
    open.fill(2);
    for j in 0..size {
        open[(j + 1) * w + 1..(j + 1) * w + 1 + size].fill(1);
    }
    for j in 0..size {
        for i in 0..size {
            let k = j * size + i;
            let wk = wet[k];
            let h = height[k] as f64;
            let (mut dx, mut dy) = (f64::INFINITY, f64::INFINITY);
            if i > 0 && wet[k - 1] != wk { dx = h / (h - height[k - 1] as f64); }
            if i < size - 1 && wet[k + 1] != wk { dx = dx.min(h / (h - height[k + 1] as f64)); }
            if j > 0 && wet[k - size] != wk { dy = h / (h - height[k - size] as f64); }
            if j < size - 1 && wet[k + size] != wk { dy = dy.min(h / (h - height[k + size] as f64)); }
            if dx == f64::INFINITY && dy == f64::INFINITY {
                continue;
            }
            let d = if dx == f64::INFINITY {
                dy
            } else if dy == f64::INFINITY {
                dx
            } else {
                let r = (dx * dx + dy * dy).sqrt();
                // `Math.sqrt(...) || 1`: 0 and NaN fall back to 1.
                dx * dy / if r == 0.0 || r.is_nan() { 1.0 } else { r }
            };
            let p = k + 2 * j + w + 1;
            t[p] = d * slow[k];
            open[p] = 2;
        }
    }
}

/// `sweepPass(T, open, slow, size, di, dj)`: one Gauss-Seidel fast-sweeping pass.
fn sweep_pass(t: &mut [f64], open: &mut [u8], slow: &[f64], size: usize, di: isize, dj: isize) -> u32 {
    let w = size + 2;
    let mut changed = 0;
    let mut j: isize = if dj > 0 { 0 } else { size as isize - 1 };
    for _ in 0..size {
        let mut i: isize = if di > 0 { 0 } else { size as isize - 1 };
        for _ in 0..size {
            let (ju, iu) = (j as usize, i as usize);
            let k = ju * size + iu;
            let p = k + 2 * ju + w + 1;
            i += di;
            if open[p] != 1 {
                continue;
            }
            open[p] = 0;
            let (l, r, u, v) = (t[p - 1], t[p + 1], t[p - w], t[p + w]);
            let a = if l < r { l } else { r };
            let b = if u < v { u } else { v };
            let f = slow[k];
            let d = if a > b { a - b } else { b - a };
            let tn = if d >= f { (if a < b { a } else { b }) + f } else { 0.5 * (a + b + (2.0 * f * f - d * d).sqrt()) };
            if tn < t[p] - 1e-4 {
                t[p] = tn;
                changed += 1;
                if open[p - 1] == 0 { open[p - 1] = 1; }
                if open[p + 1] == 0 { open[p + 1] = 1; }
                if open[p - w] == 0 { open[p - w] = 1; }
                if open[p + w] == 0 { open[p + w] = 1; }
            }
        }
        j += dj;
    }
    changed
}

/// `sweep(T, open, slow, size)`: the four sweep orderings.
fn sweep(t: &mut [f64], open: &mut [u8], slow: &[f64], size: usize) -> u32 {
    sweep_pass(t, open, slow, size, 1, 1)
        + sweep_pass(t, open, slow, size, -1, 1)
        + sweep_pass(t, open, slow, size, 1, -1)
        + sweep_pass(t, open, slow, size, -1, -1)
}

/// `signedTau(T, wet, size)`: travel time, positive offshore, negative on land.
fn signed_tau(t: &[f64], wet: &[u8], size: usize) -> Vec<f32> {
    let mut tau = vec![0.0f32; size * size];
    for j in 0..size {
        for i in 0..size {
            let k = j * size + i;
            let tv = t[k + 2 * j + size + 3];
            tau[k] = if tv == f64::INFINITY { 0.0 } else if wet[k] != 0 { tv as f32 } else { (-tv) as f32 };
        }
    }
    tau
}

/// `frontDir(tau, c, dirX, dirZ, coh, size, texel)`: incoming wave direction and its coherence.
fn front_dir(tau: &[f32], c: &[f32], dir_x: &mut [f32], dir_z: &mut [f32], coh: &mut [f32], size: usize, texel: f64) {
    for j in 0..size {
        let jm: isize = if j > 0 { -(size as isize) } else { 0 };
        let jp: isize = if j < size - 1 { size as isize } else { 0 };
        for i in 0..size {
            let k = j * size + i;
            let im: isize = if i > 0 { -1 } else { 0 };
            let ip: isize = if i < size - 1 { 1 } else { 0 };
            let at = |o: isize| tau[(k as isize + o) as usize] as f64;
            let gx = at(ip) - at(im);
            let gz = at(jp) - at(jm);
            let g = (gx * gx + gz * gz).sqrt();
            if g > 1e-9 {
                dir_x[k] = (-gx / g) as f32;
                dir_z[k] = (-gz / g) as f32;
            }
            let q = ((g / (2.0 * texel) * c[k] as f64 - 0.7) / 0.25).max(0.0).min(1.0);
            coh[k] = (q * q * (3.0 - 2.0 * q)) as f32;
        }
    }
}

/// `curvature(dirX, dirZ, coh, size, texel)`: clamped front convergence, weighted by coherence.
fn curvature(dir_x: &[f32], dir_z: &[f32], coh: &[f32], size: usize, texel: f64) -> Vec<f32> {
    let mut kappa = vec![0.0f32; size * size];
    for j in 0..size {
        let jm: isize = if j > 0 { -(size as isize) } else { 0 };
        let jp: isize = if j < size - 1 { size as isize } else { 0 };
        for i in 0..size {
            let k = j * size + i;
            let im: isize = if i > 0 { -1 } else { 0 };
            let ip: isize = if i < size - 1 { 1 } else { 0 };
            let x = |o: isize| dir_x[(k as isize + o) as usize] as f64;
            let z = |o: isize| dir_z[(k as isize + o) as usize] as f64;
            let kp = -(x(ip) - x(im) + z(jp) - z(jm)) / (2.0 * texel);
            kappa[k] = (KAPPA_MAX.min((-KAPPA_MAX).max(kp)) * coh[k] as f64) as f32;
        }
    }
    kappa
}

/// Bilinear weights + base index of a backtrace point (shared by rayTube / surfShelter).
#[inline]
fn bilin(x: f64, y: f64, size: usize) -> (usize, [f64; 4]) {
    // `x | 0` truncates toward zero; the loops break before x or y go negative.
    let ii = ((size - 2) as i64).min(x as i32 as i64) as isize;
    let jj = ((size - 2) as i64).min(y as i32 as i64) as isize;
    let m = (jj * size as isize + ii) as usize;
    let fx = x - ii as f64;
    let fy = y - jj as f64;
    (m, [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy])
}

#[inline]
fn lerp4(a: &[f32], m: usize, size: usize, w: &[f64; 4]) -> f64 {
    a[m] as f64 * w[0] + a[m + 1] as f64 * w[1] + a[m + size] as f64 * w[2] + a[m + size + 1] as f64 * w[3]
}

/// `rayTube(kappa, dirX, dirZ, sdf, size, texel)`: integrated ray-tube convergence at half resolution.
fn ray_tube(kappa: &[f32], dir_x: &[f32], dir_z: &[f32], sdf: &[f32], size: usize, texel: f64) -> Vec<f32> {
    let h = size >> 1;
    let mut g_out = vec![0.0f32; h * h];
    let ds = RAY_STEP * texel;
    let steps = (2.5 * RAY_L / ds).ceil() as usize;
    let wts: Vec<f32> = (0..steps).map(|s| ((-(s as f64) * ds / RAY_L).exp() * ds) as f32).collect();
    for jb in 0..h {
        for ib in 0..h {
            let (i, j) = (2 * ib, 2 * jb);
            let k = j * size + i;
            let band = ((RAY_BAND - sdf[k] as f64) / 80.0).max(0.0).min(1.0);
            if (sdf[k] as f64) < -3.0 * texel || band == 0.0 {
                continue;
            }
            let (mut x, mut y, mut g) = (i as f64, j as f64, 0.0f64);
            for &wt in &wts {
                let (m, w) = bilin(x, y, size);
                g += wt as f64 * lerp4(kappa, m, size, &w);
                x -= RAY_STEP * lerp4(dir_x, m, size, &w);
                y -= RAY_STEP * lerp4(dir_z, m, size, &w);
                if x < 0.0 || y < 0.0 || x > (size - 1) as f64 || y > (size - 1) as f64 {
                    break;
                }
            }
            g_out[jb * h + ib] = (g * band) as f32;
        }
    }
    g_out
}

/// `packTravel(tau, dirX, dirZ, G, height, fade, size)`: RGBA = tau, dir.xz, shoaling gain.
fn pack_travel(tau: &[f32], dir_x: &[f32], dir_z: &[f32], g_half: &[f32], height: &[f32], fade: &[f32], size: usize) -> Vec<f32> {
    let h = size >> 1;
    let mut data = vec![0.0f32; size * size * 4];
    for j in 0..size {
        let y = ((h - 1) as f64).min(j as f64 * 0.5);
        let jb = (h - 2).min(y as usize);
        let fy = y - jb as f64;
        for i in 0..size {
            let x = ((h - 1) as f64).min(i as f64 * 0.5);
            let ib = (h - 2).min(x as usize);
            let fx = x - ib as f64;
            let m = jb * h + ib;
            let gg = |q: usize| g_half[q] as f64;
            let g = (gg(m) * (1.0 - fx) + gg(m + 1) * fx) * (1.0 - fy) + (gg(m + h) * (1.0 - fx) + gg(m + h + 1) * fx) * fy;
            let k = j * size + i;
            let green = 1.0 / (1.0f64.min(0.04f64.max((-(height[k] as f64)).max(0.6) / DMAX))).sqrt().sqrt();
            data[k * 4] = tau[k];
            data[k * 4 + 1] = dir_x[k];
            data[k * 4 + 2] = dir_z[k];
            let gain = if g == 0.0 { green } else { green * (0.5 * g).exp() };
            data[k * 4 + 3] = (2.5f64.min(0.3f64.max(gain)) * fade[k] as f64) as f32;
        }
    }
    data
}

const SMAX: f64 = 6.0;
const HYST: f64 = 0.3;
const S_STEP: f64 = 1.5;
const S_DEEP: f64 = 12.0;

/// `surfShelter(height, dirX, dirZ, sdf, size, texel)`: shallowest bar depth crossed upwave.
fn surf_shelter(height: &[f32], dir_x: &[f32], dir_z: &[f32], sdf: &[f32], size: usize, texel: f64) -> Vec<f32> {
    let mut s_out = vec![SMAX as f32; size * size];
    let steps = (1500.0 / (S_STEP * texel)).ceil() as usize;
    for j in 0..size {
        for i in 0..size {
            let k = j * size + i;
            if sdf[k] > 400.0 || sdf[k] < -60.0 {
                continue;
            }
            let (mut x, mut y) = (i as f64, j as f64);
            let mut wet = false;
            let mut run_max = f64::NEG_INFINITY;
            let mut s = SMAX;
            for _ in 0..steps {
                let (m, w) = bilin(x, y, size);
                let d = -lerp4(height, m, size, &w);
                if d > 0.0 {
                    wet = true;
                }
                if wet {
                    if d <= 0.0 && run_max > HYST {
                        s = 0.0;
                        break;
                    }
                    if d > S_DEEP {
                        break;
                    }
                    if d < run_max - HYST && d < s {
                        s = d;
                    }
                    if d > run_max {
                        run_max = d;
                    }
                }
                x -= S_STEP * lerp4(dir_x, m, size, &w);
                y -= S_STEP * lerp4(dir_z, m, size, &w);
                if x < 0.0 || y < 0.0 || x > (size - 1) as f64 || y > (size - 1) as f64 {
                    break;
                }
            }
            s_out[k] = s.max(0.0) as f32;
        }
    }
    box_blur(&box_blur(&s_out, size, 2), size, 2)
}

/// Output of `bakeShoreMapCpu` (plus the worker's `contact` tile).
#[derive(Clone)]
pub struct ShoreMapCpu {
    pub extent: f64,
    pub size: usize,
    /// RGBA: bed height, blurred signed distance to shore (m, + offshore), d(sdf)/dx, d(sdf)/dz.
    pub data: Vec<f32>,
    /// RGBA: signed travel time (s), incoming direction x, z, shoaling gain.
    pub travel_data: Vec<f32>,
    /// R: surf shelter (bar depth in m, 6 = open).
    pub surf_data: Vec<f32>,
    /// `map.contact`, baked by the worker for the cove.
    pub contact: Option<ContactTile>,
}

/// Obstacle callback raised above the bed (e.g. [`rock_dome`]).
pub type Obstacle = dyn Fn(f64, f64) -> f64 + Sync;

/// `bakeShoreMapCpu(heightFn, extent, size = 512, obstacle = null)`.
pub fn bake_shore_map_cpu(height_fn: &(dyn Fn(f64, f64) -> f64 + Sync), extent: f64, size: usize, obstacle: Option<&Obstacle>) -> ShoreMapCpu {
    let texel = extent / size as f64;
    let n = size * size;
    let mut bed = vec![0.0f32; n];
    let mut height = vec![0.0f32; n];
    let mut land = vec![0u8; n];
    let mut sea = vec![0u8; n];
    for j in 0..size {
        for i in 0..size {
            let x = ((i as f64 + 0.5) / size as f64 - 0.5) * extent;
            let z = ((j as f64 + 0.5) / size as f64 - 0.5) * extent;
            let h = height_fn(x, z);
            let k = j * size + i;
            land[k] = (h > 0.0) as u8;
            sea[k] = (h <= 0.0) as u8;
            bed[k] = h as f32;
            height[k] = match obstacle {
                Some(o) => h.max(o(x, z)) as f32,
                None => h as f32,
            };
        }
    }
    let to_land = edt2d(&land, size);
    let to_sea = edt2d(&sea, size);
    let mut sdf = vec![0.0f32; n];
    for k in 0..n {
        sdf[k] = if sea[k] != 0 { (to_land[k].sqrt() - 0.5) * texel } else { -(to_sea[k].sqrt() - 0.5) * texel } as f32;
    }
    let sdf = box_blur(&box_blur(&sdf, size, 2), size, 2);

    let mut data = vec![0.0f32; n * 4];
    let s = |x: isize, y: isize| sdf[(size as isize - 1).min(0.max(y)) as usize * size + (size as isize - 1).min(0.max(x)) as usize] as f64;
    for j in 0..size {
        for i in 0..size {
            let k = j * size + i;
            let (ii, jj) = (i as isize, j as isize);
            data[k * 4] = bed[k];
            data[k * 4 + 1] = sdf[k];
            data[k * 4 + 2] = ((s(ii + 1, jj) - s(ii - 1, jj)) / (2.0 * texel)) as f32;
            data[k * 4 + 3] = ((s(ii, jj + 1) - s(ii, jj - 1)) / (2.0 * texel)) as f32;
        }
    }

    let wet = wet_mask(&sea, size);
    let mut c = vec![0.0f32; n];
    let mut slow = vec![0.0f64; n];
    speeds(&height, &mut c, &mut slow, texel);
    let pn = (size + 2) * (size + 2);
    let mut t = vec![f64::INFINITY; pn];
    let mut open = vec![0u8; pn];
    seed(&mut t, &mut open, &height, &wet, &slow, size);
    for _ in 0..12 {
        if sweep(&mut t, &mut open, &slow, size) == 0 {
            break;
        }
    }
    let tau = box_blur(&box_blur(&signed_tau(&t, &wet, size), size, 2), size, 2);
    let mut dir_x = vec![0.0f32; n];
    let mut dir_z = vec![0.0f32; n];
    let mut coh = vec![0.0f32; n];
    front_dir(&tau, &c, &mut dir_x, &mut dir_z, &mut coh, size, texel);
    let kappa = box_blur(&box_blur(&curvature(&dir_x, &dir_z, &coh, size, texel), size, 2), size, 2);
    let fade = box_blur(&box_blur(&coh, size, 2), size, 2);
    let g_half = ray_tube(&kappa, &dir_x, &dir_z, &sdf, size, texel);
    let travel_data = pack_travel(&tau, &dir_x, &dir_z, &g_half, &height, &fade, size);
    let surf_data = surf_shelter(&height, &dir_x, &dir_z, &sdf, size, texel);

    ShoreMapCpu { extent, size, data, travel_data, surf_data, contact: None }
}

/// `rockDome(rock)`: the 8.5 m dome (4 m high) that stands in for the hero
/// rock in the travel-time and surf bakes. `-inf` outside so `max` keeps the bed.
pub fn rock_dome(rock: (f64, f64)) -> impl Fn(f64, f64) -> f64 + Sync + Send + Copy {
    move |x, z| {
        let q = ((x - rock.0) * (x - rock.0) + (z - rock.1) * (z - rock.1)) / (8.5 * 8.5);
        if q < 1.0 { 4.0 * (1.0 - q) } else { f64::NEG_INFINITY }
    }
}

/// `shoreMap.worker.js` + `bakeShoreMapAsync`'s worker path: bake the island
/// shore (with the hero-rock dome) and the cove contact tile on a std thread.
/// Upstream: `bakeShoreMapAsync(device, islandHeight, 1800, 512, heroRock)` in `main.js`.
pub fn bake_island_shore_async(extent: f64, size: usize, rock: Option<(f64, f64)>) -> std::thread::JoinHandle<ShoreMapCpu> {
    std::thread::Builder::new()
        .name("uw-shore-bake".into())
        .spawn(move || bake_island_shore(extent, size, rock))
        .expect("spawn shore bake thread")
}

/// Synchronous body of the worker (`self.onmessage` in `shoreMap.worker.js`).
pub fn bake_island_shore(extent: f64, size: usize, rock: Option<(f64, f64)>) -> ShoreMapCpu {
    use crate::scene::island_height::island_height;
    let dome = rock.map(rock_dome);
    let mut map = bake_shore_map_cpu(&island_height, extent, size, dome.as_ref().map(|d| d as &Obstacle));
    let mut footprints: Vec<Footprint> = coastal_memory::cove_rocks();
    footprints.extend(coastal_memory::cove_piles());
    map.contact = Some(coastal_memory::bake_contact_tile(&island_height, &footprints, &map));
    map
}

/// `floatToHalf(val)` (`src/engine/mipgen.js`): f32 -> binary16 with the
/// upstream rounding (add half an ulp, truncate) and clamp to +-65504.
pub fn float_to_half(val: f32) -> u16 {
    let x = val.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32 - 112;
    let mant = x & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x0000_1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    // JS `|` of the shifted mantissa may carry into the exponent, as here.
    sign | (((exp as u32) << 10) | ((mant + 0x0000_1000) >> 13)) as u16
}

/// `f32ToF16Array(src)`.
pub fn f32_to_f16_array(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| float_to_half(v)).collect()
}

/// `uploadTexture(device, { dimension: '2d', format, width, height, data, label })`
/// from `@gelatin/engine/compute`: a 1-mip `TEXTURE_BINDING | COPY_DST` texture.
pub(crate) fn upload_half_texture(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, format: wgpu::TextureFormat, width: u32, height: u32, data: &[f32]) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let bpp = format.block_copy_size(None).expect("uncompressed format");
    let half = f32_to_f16_array(data);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&half),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * bpp), rows_per_image: Some(height) },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    tex
}

/// The uploaded shore map (`uploadShoreMap` result). Field names follow the JS
/// object: `texture`, `travel`, `surf`, `history`, `rock_field`.
pub struct ShoreMap {
    pub cpu: ShoreMapCpu,
    pub shore_tex: wgpu::Texture,
    pub travel_tex: wgpu::Texture,
    pub surf_tex: wgpu::Texture,
    /// `uw-cove-history`: 256² x 2 rgba16float, written by [`coastal_memory::CoastalMemory`].
    pub history_tex: wgpu::Texture,
    /// `shore.texture`: rgba16float bed / sdf / grad.
    pub texture: wgpu::TextureView,
    /// `shore.travel`: rgba16float tau / dir / gain.
    pub travel: wgpu::TextureView,
    /// `shore.surf`: r16float shelter depth.
    pub surf: wgpu::TextureView,
    /// `shore.history`: 2d-array view of `history_tex`.
    pub history: wgpu::TextureView,
    /// `shore.rockField`: set later by the terrain (`uw-rock-boundaries`, see
    /// [`crate::water::rock_field::upload_rock_boundaries`]).
    pub rock_field: Option<wgpu::TextureView>,
}

impl ShoreMap {
    pub fn extent(&self) -> f64 {
        self.cpu.extent
    }
    pub fn size(&self) -> usize {
        self.cpu.size
    }
}

/// `uploadShoreMap(device, cpu)`.
pub fn upload_shore_map(device: &wgpu::Device, queue: &wgpu::Queue, cpu: ShoreMapCpu) -> ShoreMap {
    let size = cpu.size as u32;
    let history_tex = coastal_memory::create_coastal_history(device);
    let shore_tex = upload_half_texture(device, queue, "uw-shore-map", wgpu::TextureFormat::Rgba16Float, size, size, &cpu.data);
    let travel_tex = upload_half_texture(device, queue, "uw-travel-map", wgpu::TextureFormat::Rgba16Float, size, size, &cpu.travel_data);
    let surf_tex = upload_half_texture(device, queue, "uw-surf-shelter", wgpu::TextureFormat::R16Float, size, size, &cpu.surf_data);
    let history = history_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    ShoreMap {
        texture: shore_tex.create_view(&Default::default()),
        travel: travel_tex.create_view(&Default::default()),
        surf: surf_tex.create_view(&Default::default()),
        history,
        cpu,
        shore_tex,
        travel_tex,
        surf_tex,
        history_tex,
        rock_field: None,
    }
}

/// `bakeShoreMap(device, heightFn, extent, size, obstacle)`: synchronous bake + upload.
pub fn bake_shore_map(device: &wgpu::Device, queue: &wgpu::Queue, height_fn: &(dyn Fn(f64, f64) -> f64 + Sync), extent: f64, size: usize, obstacle: Option<&Obstacle>) -> ShoreMap {
    upload_shore_map(device, queue, bake_shore_map_cpu(height_fn, extent, size, obstacle))
}

/// What `main.js` does: `bakeShoreMapAsync(device, islandHeight, 1800, 512, heroRock)`.
/// Bakes on a worker thread, then uploads.
pub fn bake_island_shore_map(device: &wgpu::Device, queue: &wgpu::Queue) -> ShoreMap {
    let rock = crate::scene::island_height::hero_rock();
    let cpu = bake_island_shore_async(ISLAND_SHORE_EXTENT, ISLAND_SHORE_SIZE, Some(rock)).join().expect("shore bake thread");
    upload_shore_map(device, queue, cpu)
}

/// Extent (m) of the island shore map in `main.js`.
pub const ISLAND_SHORE_EXTENT: f64 = 1800.0;
/// Resolution of the island shore map in `main.js`.
pub const ISLAND_SHORE_SIZE: usize = 512;
