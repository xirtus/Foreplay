// SPDX-License-Identifier: MPL-2.0
//! Signed-distance volumes shared by snow and sand: meshes from surface nets, and the hash that
//! keys sparse bricks.
use crate::util::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Brick keys are three small integers; a multiply and a shift spread them well enough.
#[derive(Default, Debug)]
pub struct KeyHash(u64);
impl Hasher for KeyHash {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, b: &[u8]) {
        b.iter().for_each(|&q| self.write_i32(q as i32));
    }
    fn write_i32(&mut self, q: i32) {
        self.0 = (self.0.rotate_left(21) ^ q as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
/// A map keyed by brick, with [`KeyHash`].
pub type Keys<T> = HashMap<(i32, i32, i32), T, BuildHasherDefault<KeyHash>>;

/// One mesh, 8 floats per vertex: position, normal, cavity (curvature), density tint.
#[derive(Default, Debug, Clone)]
pub struct Mesh {
    pub v: Vec<f32>,
    pub i: Vec<u32>,
}

/// Naive surface nets over a dense grid; `vox` in metres, `org` is the position of sample 0.
pub fn surface_nets(
    phi: &[f32],
    d: [usize; 3],
    vox: f32,
    org: V3,
    lo: [usize; 3],
    hi: [usize; 3],
    scratch: &mut Vec<u32>,
    out: &mut Mesh,
) {
    out.v.clear();
    out.i.clear();
    let (nx, ny, nz) = (d[0], d[1], d[2]);
    let (sy, sz) = (nx, nx * ny);
    scratch.clear();
    scratch.resize(nx * ny * nz, u32::MAX);
    let cl = |a: isize, n: usize| a.clamp(0, n as isize - 1) as usize;
    let at = |x: isize, y: isize, z: isize| phi[cl(z, nz) * sz + cl(y, ny) * sy + cl(x, nx)];
    for z in lo[2]..hi[2] {
        for y in lo[1]..hi[1] {
            let row = z * sz + y * sy;
            for x in lo[0]..hi[0] {
                let k = row + x;
                let c = [
                    phi[k],
                    phi[k + 1],
                    phi[k + sy],
                    phi[k + sy + 1],
                    phi[k + sz],
                    phi[k + sz + 1],
                    phi[k + sz + sy],
                    phi[k + sz + sy + 1],
                ];
                let mut mask = 0;
                for (b, v) in c.iter().enumerate() {
                    if *v < 0.0 {
                        mask |= 1 << b;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let (mut p, mut n) = (v3(0.0, 0.0, 0.0), 0.0);
                const E: [(usize, usize); 12] = [
                    (0, 1),
                    (2, 3),
                    (4, 5),
                    (6, 7),
                    (0, 2),
                    (1, 3),
                    (4, 6),
                    (5, 7),
                    (0, 4),
                    (1, 5),
                    (2, 6),
                    (3, 7),
                ];
                for (a, b) in E {
                    if (c[a] < 0.0) != (c[b] < 0.0) {
                        let t = c[a] / (c[a] - c[b]);
                        let pa = v3((a & 1) as f32, ((a >> 1) & 1) as f32, ((a >> 2) & 1) as f32);
                        let pb = v3((b & 1) as f32, ((b >> 1) & 1) as f32, ((b >> 2) & 1) as f32);
                        p += pa + (pb - pa) * t;
                        n += 1.0;
                    }
                }
                p = p * (1.0 / n);
                let g = p + v3(x as f32, y as f32, z as f32);
                // trilinear gradient on a one-voxel stencil
                let tri = |q: V3| {
                    let (fx, fy, fz) = (q.x.floor(), q.y.floor(), q.z.floor());
                    let (ix, iy, iz) = (fx as isize, fy as isize, fz as isize);
                    let (u, v, w) = (q.x - fx, q.y - fy, q.z - fz);
                    let a = lerp(
                        lerp(at(ix, iy, iz), at(ix + 1, iy, iz), u),
                        lerp(at(ix, iy + 1, iz), at(ix + 1, iy + 1, iz), u),
                        v,
                    );
                    let b = lerp(
                        lerp(at(ix, iy, iz + 1), at(ix + 1, iy, iz + 1), u),
                        lerp(at(ix, iy + 1, iz + 1), at(ix + 1, iy + 1, iz + 1), u),
                        v,
                    );
                    lerp(a, b, w)
                };
                let e = 0.9;
                let (xp, xm) = (tri(g + v3(e, 0.0, 0.0)), tri(g - v3(e, 0.0, 0.0)));
                let (yp, ym) = (tri(g + v3(0.0, e, 0.0)), tri(g - v3(0.0, e, 0.0)));
                let (zp, zm) = (tri(g + v3(0.0, 0.0, e)), tri(g - v3(0.0, 0.0, e)));
                let nn = v3(xp - xm, yp - ym, zp - zm).norm();
                // cavity: how much solid sits two voxels out along the normal
                let far = tri(g + nn * 2.5) / vox;
                let cav = clamp(1.0 - far / 2.5, -1.0, 1.0);
                scratch[k] = (out.v.len() / 8) as u32;
                let w = org + g * vox;
                out.v
                    .extend_from_slice(&[w.x, w.y, w.z, nn.x, nn.y, nn.z, cav, 0.0]);
            }
        }
    }
    let mut quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
            return;
        }
        if flip {
            out.i.extend_from_slice(&[a, b, c, a, c, d]);
        } else {
            out.i.extend_from_slice(&[a, c, b, a, d, c]);
        }
    };
    for z in lo[2] + 1..hi[2] {
        for y in lo[1] + 1..hi[1] {
            for x in lo[0] + 1..hi[0] {
                let k = z * sz + y * sy + x;
                let s = phi[k] < 0.0;
                if s != (phi[k + 1] < 0.0) {
                    quad(
                        scratch[k],
                        scratch[k - sy],
                        scratch[k - sy - sz],
                        scratch[k - sz],
                        s,
                    );
                }
                if s != (phi[k + sy] < 0.0) {
                    quad(
                        scratch[k],
                        scratch[k - sz],
                        scratch[k - 1 - sz],
                        scratch[k - 1],
                        s,
                    );
                }
                if s != (phi[k + sz] < 0.0) {
                    quad(
                        scratch[k],
                        scratch[k - 1],
                        scratch[k - 1 - sy],
                        scratch[k - sy],
                        s,
                    );
                }
            }
        }
    }
}
