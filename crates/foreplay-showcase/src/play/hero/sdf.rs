//! Signed-distance modelling kit for the procedural characters: exact /
//! near-exact primitives, smooth booleans, 3D value noise, a narrow-band
//! surface-nets polygoniser and SDF ambient occlusion.
//!
//! Bodies, garments, hair and shoes are all authored as distance fields in
//! the bind pose and polygonised once at load; the skinning layer then only
//! moves vertices.

use bevy_math::{Quat, Vec2, Vec3};

// ------------------------------------------------------------ booleans

/// Polynomial smooth minimum (radius `k`).
#[inline]
pub fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Polynomial smooth maximum.
#[inline]
pub fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

/// Smooth subtraction `a - b`.
#[inline]
pub fn ssub(a: f32, b: f32, k: f32) -> f32 {
    smax(a, -b, k)
}

#[inline]
pub fn sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ------------------------------------------------------------ primitives

#[inline]
pub fn sphere(p: Vec3, c: Vec3, r: f32) -> f32 {
    (p - c).length() - r
}

/// Ellipsoid (iq's bound-corrected approximation), axis aligned.
#[inline]
pub fn ellipsoid(p: Vec3, c: Vec3, r: Vec3) -> f32 {
    let q = p - c;
    let k0 = (q / r).length();
    let k1 = (q / (r * r)).length();
    if k1 < 1e-9 {
        return -r.min_element();
    }
    k0 * (k0 - 1.0) / k1
}

/// Rotated ellipsoid: `rot` maps local axes to world.
#[inline]
pub fn ellipsoid_rot(p: Vec3, c: Vec3, r: Vec3, rot: Quat) -> f32 {
    ellipsoid(rot.inverse() * (p - c), Vec3::ZERO, r)
}

/// Capsule between `a` and `b`.
#[inline]
pub fn capsule(p: Vec3, a: Vec3, b: Vec3, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = (pa.dot(ba) / ba.length_squared().max(1e-12)).clamp(0.0, 1.0);
    (pa - ba * h).length() - r
}

/// Exact round cone (iq): sphere `ra` at `a` swept to sphere `rb` at `b`.
pub fn round_cone(p: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> f32 {
    let ba = b - a;
    let l2 = ba.length_squared();
    if l2 < 1e-12 {
        return sphere(p, a, ra.max(rb));
    }
    let rr = ra - rb;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let xv = pa * l2 - ba * y;
    let x2 = xv.length_squared();
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = rr.signum() * rr * rr * x2;
    if z.signum() * a2 * z2 > k {
        return (x2 + z2).sqrt() * il2 - rb;
    }
    if y.signum() * a2 * y2 < k {
        return (x2 + y2).sqrt() * il2 - ra;
    }
    ((x2 * a2 * il2).sqrt() + y * rr) * il2 - ra
}

/// Rounded box centred at `c`, rotated by `rot`, half extents `b`, rounding `r`.
#[inline]
pub fn round_box(p: Vec3, c: Vec3, b: Vec3, rot: Quat, r: f32) -> f32 {
    let q = (rot.inverse() * (p - c)).abs() - (b - Vec3::splat(r));
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - r
}

/// Distance from `p` to segment `ab` and the clamped parameter along it.
#[inline]
pub fn seg_dist(p: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let pa = p - a;
    let ba = b - a;
    let h = (pa.dot(ba) / ba.length_squared().max(1e-12)).clamp(0.0, 1.0);
    ((pa - ba * h).length(), h)
}

/// 2D ellipse distance approximation (for cross sections).
#[inline]
pub fn ellipse2(p: Vec2, r: Vec2) -> f32 {
    let k0 = (p / r).length();
    let k1 = (p / (r * r)).length();
    if k1 < 1e-9 {
        return -r.min_element();
    }
    k0 * (k0 - 1.0) / k1
}

// ------------------------------------------------------------ noise

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x8da6_b343)
        ^ (iy as u32).wrapping_mul(0xd816_3841)
        ^ (iz as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x9E37_79B9);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

/// Smooth 3D value noise in [0, 1].
pub fn vnoise3(p: Vec3, seed: u32) -> f32 {
    let f = p.floor();
    let t = p - f;
    let w = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
    let mut acc = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let wx = if dx == 0 { 1.0 - w.x } else { w.x };
                let wy = if dy == 0 { 1.0 - w.y } else { w.y };
                let wz = if dz == 0 { 1.0 - w.z } else { w.z };
                acc += wx * wy * wz * hash3(x + dx, y + dy, z + dz, seed);
            }
        }
    }
    acc
}

/// Fractal value noise, roughly in [0, 1].
pub fn fbm3(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut a = 0.5;
    let mut f = 1.0;
    let mut s = 0.0;
    let mut n = 0.0;
    for o in 0..octaves {
        s += a * vnoise3(p * f, seed.wrapping_add(o * 101));
        n += a;
        a *= 0.5;
        f *= 2.03;
    }
    s / n
}

// ------------------------------------------------------------ polygoniser

/// A polygonised SDF surface (positions + smooth gradient normals).
#[derive(Clone, Debug, Default)]
pub struct Surf {
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    pub idx: Vec<u32>,
}

/// Numerical gradient (central differences).
pub fn gradient<F: Fn(Vec3) -> f32>(f: &F, p: Vec3, e: f32) -> Vec3 {
    Vec3::new(
        f(p + Vec3::X * e) - f(p - Vec3::X * e),
        f(p + Vec3::Y * e) - f(p - Vec3::Y * e),
        f(p + Vec3::Z * e) - f(p - Vec3::Z * e),
    ) / (2.0 * e)
}

/// Narrow-band surface nets over the box `lo..hi` at voxel size `h`.
///
/// The field is sampled on 4-voxel blocks first; blocks whose centre is
/// farther than their circumradius (with slack for non-Lipschitz noise) are
/// skipped. Vertices are projected once onto the zero set along the gradient,
/// normals come from the gradient. Work is split over threads by z slab.
pub fn polygonize<F: Fn(Vec3) -> f32 + Sync>(f: &F, lo: Vec3, hi: Vec3, h: f32) -> Surf {
    const B: usize = 4;
    let n = ((hi - lo) / h).ceil();
    let nx = (n.x as usize).max(2) + 1;
    let ny = (n.y as usize).max(2) + 1;
    let nz = (n.z as usize).max(2) + 1;
    let (bx, by, bz) = ((nx - 1).div_ceil(B), (ny - 1).div_ceil(B), (nz - 1).div_ceil(B));
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let mut val = vec![f32::NAN; nx * ny * nz];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 8);

    // ---- block activity and per-block samples (parallel over block z slabs)
    let slab = bz.div_ceil(threads);
    let pt = |i: usize, j: usize, k: usize| lo + Vec3::new(i as f32, j as f32, k as f32) * h;
    let results: Vec<Vec<(usize, f32)>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for t in 0..threads {
            let z0 = t * slab;
            let z1 = ((t + 1) * slab).min(bz);
            let f = &f;
            hs.push(s.spawn(move || {
                let mut out: Vec<(usize, f32)> = Vec::new();
                let mut fill: Vec<(usize, f32)> = Vec::new();
                for kb in z0..z1 {
                    for jb in 0..by {
                        for ib in 0..bx {
                            let (i0, j0, k0) = (ib * B, jb * B, kb * B);
                            let (i1, j1, k1) = ((i0 + B).min(nx - 1), (j0 + B).min(ny - 1), (k0 + B).min(nz - 1));
                            let c = (pt(i0, j0, k0) + pt(i1, j1, k1)) * 0.5;
                            let d = f(c);
                            let rad = (pt(i1, j1, k1) - pt(i0, j0, k0)).length() * 0.5;
                            if d.abs() > rad * 1.6 + h * 2.0 {
                                // far block: remember its sign for samples nobody evaluates
                                for k in k0..=k1 {
                                    for j in j0..=j1 {
                                        for i in i0..=i1 {
                                            fill.push((idx(i, j, k), d));
                                        }
                                    }
                                }
                                continue;
                            }
                            for k in k0..=k1 {
                                for j in j0..=j1 {
                                    for i in i0..=i1 {
                                        out.push((idx(i, j, k), f(pt(i, j, k))));
                                    }
                                }
                            }
                        }
                    }
                }
                // exact samples first, sign fills tagged with NaN-payload ordering after
                out.push((usize::MAX, 0.0));
                out.extend(fill);
                out
            }));
        }
        hs.into_iter().map(|h| h.join().expect("sdf worker")).collect()
    });
    let mut fills: Vec<(usize, f32)> = Vec::new();
    for r in results {
        let mut exact = true;
        for (i, d) in r {
            if i == usize::MAX {
                exact = false;
                continue;
            }
            if exact {
                val[i] = d;
            } else {
                fills.push((i, d));
            }
        }
    }
    for (i, d) in fills {
        if val[i].is_nan() {
            val[i] = d;
        }
    }

    // ---- one vertex per sign-changing cell
    let (cx, cy, cz) = (nx - 1, ny - 1, nz - 1);
    let cidx = |i: usize, j: usize, k: usize| (k * cy + j) * cx + i;
    let mut cell_vert = vec![u32::MAX; cx * cy * cz];
    let mut surf = Surf::default();
    const CORNERS: [(usize, usize, usize); 8] =
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)];
    const EDGES: [(usize, usize); 12] =
        [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
    for k in 0..cz {
        for j in 0..cy {
            for i in 0..cx {
                let mut v = [0.0f32; 8];
                let mut inside = 0;
                for (c, &(di, dj, dk)) in CORNERS.iter().enumerate() {
                    v[c] = val[idx(i + di, j + dj, k + dk)];
                    if v[c] < 0.0 {
                        inside += 1;
                    }
                }
                if inside == 0 || inside == 8 {
                    continue;
                }
                let mut acc = Vec3::ZERO;
                let mut cnt = 0.0;
                for &(a, b) in &EDGES {
                    if (v[a] < 0.0) != (v[b] < 0.0) {
                        let t = v[a] / (v[a] - v[b]);
                        let pa = Vec3::new(CORNERS[a].0 as f32, CORNERS[a].1 as f32, CORNERS[a].2 as f32);
                        let pb = Vec3::new(CORNERS[b].0 as f32, CORNERS[b].1 as f32, CORNERS[b].2 as f32);
                        acc += pa + (pb - pa) * t;
                        cnt += 1.0;
                    }
                }
                let p = pt(i, j, k) + acc / cnt * h;
                cell_vert[cidx(i, j, k)] = surf.pos.len() as u32;
                surf.pos.push(p);
            }
        }
    }
    // ---- quads across sign-changing grid edges
    emit_quads(&val, nx, ny, nz, &cell_vert, &mut surf.idx);

    // ---- project onto the zero set and take gradient normals
    let e = h * 0.35;
    let mut pos = std::mem::take(&mut surf.pos);
    let chunk = pos.len().div_ceil(threads).max(1);
    let normals: Vec<Vec3> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for part in pos.chunks_mut(chunk) {
            let f = &f;
            hs.push(s.spawn(move || {
                let mut ns = Vec::with_capacity(part.len());
                for p in part.iter_mut() {
                    let g = gradient(f, *p, e);
                    let gl2 = g.length_squared();
                    if gl2 > 1e-8 {
                        let d = f(*p);
                        let step = (g * (d / gl2)).clamp_length_max(h * 0.75);
                        *p -= step;
                    }
                    let g2 = gradient(f, *p, e);
                    ns.push(g2.try_normalize().unwrap_or(g.try_normalize().unwrap_or(Vec3::Y)));
                }
                ns
            }));
        }
        hs.into_iter().flat_map(|h| h.join().expect("sdf worker")).collect()
    });
    surf.pos = pos;
    surf.nrm = normals;
    surf
}

/// Surface-nets face emission: one quad per sign-changing grid edge, joining
/// the four cells around it, wound so the front faces outward (towards +SDF).
fn emit_quads(val: &[f32], nx: usize, ny: usize, nz: usize, cell_vert: &[u32], out: &mut Vec<u32>) {
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let (cx, cy) = (nx - 1, ny - 1);
    let cidx = |i: usize, j: usize, k: usize| (k * cy + j) * cx + i;
    let quad = |c: [u32; 4], flip: bool, out: &mut Vec<u32>| {
        if c.contains(&u32::MAX) {
            return;
        }
        if flip {
            out.extend_from_slice(&[c[0], c[2], c[1], c[0], c[3], c[2]]);
        } else {
            out.extend_from_slice(&[c[0], c[1], c[2], c[0], c[2], c[3]]);
        }
    };
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let a = val[idx(i, j, k)] < 0.0;
                // edge along +x: cells (i, j-1|j, k-1|k)
                if i + 1 < nx && j >= 1 && k >= 1 && j < ny - 1 && k < nz - 1 {
                    let b = val[idx(i + 1, j, k)] < 0.0;
                    if a != b {
                        let c = [
                            cell_vert[cidx(i, j - 1, k - 1)],
                            cell_vert[cidx(i, j, k - 1)],
                            cell_vert[cidx(i, j, k)],
                            cell_vert[cidx(i, j - 1, k)],
                        ];
                        quad(c, !a, out);
                    }
                }
                // edge along +y: cells (i-1|i, j, k-1|k)
                if j + 1 < ny && i >= 1 && k >= 1 && i < nx - 1 && k < nz - 1 {
                    let b = val[idx(i, j + 1, k)] < 0.0;
                    if a != b {
                        let c = [
                            cell_vert[cidx(i - 1, j, k - 1)],
                            cell_vert[cidx(i - 1, j, k)],
                            cell_vert[cidx(i, j, k)],
                            cell_vert[cidx(i, j, k - 1)],
                        ];
                        quad(c, !a, out);
                    }
                }
                // edge along +z: cells (i-1|i, j-1|j, k)
                if k + 1 < nz && i >= 1 && j >= 1 && i < nx - 1 && j < ny - 1 {
                    let b = val[idx(i, j, k + 1)] < 0.0;
                    if a != b {
                        let c = [
                            cell_vert[cidx(i - 1, j - 1, k)],
                            cell_vert[cidx(i, j - 1, k)],
                            cell_vert[cidx(i, j, k)],
                            cell_vert[cidx(i - 1, j, k)],
                        ];
                        quad(c, !a, out);
                    }
                }
            }
        }
    }
}

/// SDF ambient occlusion (iq): 1 = open, 0 = buried.
pub fn sdf_ao<F: Fn(Vec3) -> f32>(f: &F, p: Vec3, n: Vec3, scale: f32) -> f32 {
    let mut occ = 0.0;
    let mut w = 1.0;
    for i in 1..=5 {
        let hh = scale * (0.12 + 0.22 * i as f32);
        let d = f(p + n * hh);
        occ += (hh - d).max(0.0) * w;
        w *= 0.7;
    }
    (1.0 - 2.2 * occ / scale).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_polygonizes_closed_and_outward() {
        let f = |p: Vec3| sphere(p, Vec3::ZERO, 0.1);
        let s = polygonize(&f, Vec3::splat(-0.13), Vec3::splat(0.13), 0.01);
        assert!(s.pos.len() > 300, "verts {}", s.pos.len());
        assert_eq!(s.idx.len() % 3, 0);
        // every vertex sits on the sphere and normals point outward
        for (p, n) in s.pos.iter().zip(&s.nrm) {
            assert!((p.length() - 0.1).abs() < 2e-3, "{p}");
            assert!(n.dot(p.normalize()) > 0.95);
        }
        // triangles wound outward: signed volume positive and ~ 4/3 pi r^3
        let mut vol = 0.0;
        for t in s.idx.chunks_exact(3) {
            let (a, b, c) = (s.pos[t[0] as usize], s.pos[t[1] as usize], s.pos[t[2] as usize]);
            vol += a.dot(b.cross(c)) / 6.0;
        }
        let exact = 4.0 / 3.0 * std::f32::consts::PI * 1e-3;
        assert!((vol - exact).abs() / exact < 0.05, "vol {vol} vs {exact}");
    }

    #[test]
    fn round_cone_matches_sphere_ends() {
        let a = Vec3::ZERO;
        let b = Vec3::Y;
        assert!((round_cone(Vec3::new(0.0, -0.5, 0.0), a, b, 0.2, 0.1) - 0.3).abs() < 1e-4);
        assert!((round_cone(Vec3::new(0.0, 1.5, 0.0), a, b, 0.2, 0.1) - 0.4).abs() < 1e-4);
    }
}
