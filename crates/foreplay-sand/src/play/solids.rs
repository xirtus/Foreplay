//! Shapes: distance fields meshed by the sand's own surface nets, and simple turned and bent solids.
use super::g3;
use crate::{Shore, V3, v3, volume::Mesh};
use bevy_math::{Mat3, Mat4, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Mesh a distance function; blocks its surface cannot reach get one value.
pub fn mesh_sdf(s: &mut Shore, lo: V3, hi: V3, vox: f32, f: impl Fn(Vec3) -> f32) -> Mesh {
    let n = |a: f32, b: f32| ((b - a) / vox).ceil() as usize + 3;
    let d = [n(lo.x, hi.x), n(lo.y, hi.y), n(lo.z, hi.z)];
    let org = lo - v3(vox, vox, vox);
    let at = |i: f32, j: f32, k: f32| g3(org) + Vec3::new(i, j, k) * vox;
    const B: usize = 5;
    let far = vox * (B as f32 * 0.5 * 1.7321 + 2.5) * 1.25;
    s.grid.clear();
    s.grid.resize(d[0] * d[1] * d[2], 0.0);
    let m = (B - 1) as f32 / 2.0;
    for k0 in (0..d[2]).step_by(B) {
        for j0 in (0..d[1]).step_by(B) {
            for i0 in (0..d[0]).step_by(B) {
                let e = f(at(i0 as f32 + m, j0 as f32 + m, k0 as f32 + m));
                let near = e.abs() < far;
                for k in k0..(k0 + B).min(d[2]) {
                    for j in j0..(j0 + B).min(d[1]) {
                        for i in i0..(i0 + B).min(d[0]) {
                            s.grid[(k * d[1] + j) * d[0] + i] = if near {
                                f(at(i as f32, j as f32, k as f32))
                            } else {
                                e
                            };
                        }
                    }
                }
            }
        }
    }
    s.grid_mesh(d[0], d[1], d[2], vox, org.x, org.y, org.z);
    s.grid_mesh.clone()
}

pub fn vertex(m: &mut Mesh, p: Vec3, n: Vec3, aux: [f32; 2]) -> u32 {
    m.v.extend([p.x, p.y, p.z, n.x, n.y, n.z, aux[0], aux[1]]);
    (m.v.len() / 8 - 1) as u32
}
pub fn at(m: &Mesh, i: usize) -> Vec3 {
    Vec3::new(m.v[i * 8], m.v[i * 8 + 1], m.v[i * 8 + 2])
}
pub fn put(m: &mut Mesh, i: usize, p: Vec3) {
    m.v[i * 8..i * 8 + 3].copy_from_slice(&p.to_array());
}
/// The same shape seen in a mirror across x = 0.
pub fn mirrored(m: &Mesh) -> Mesh {
    let mut o = m.clone();
    for v in o.v.chunks_exact_mut(8) {
        v[0] = -v[0];
        v[3] = -v[3];
    }
    for t in o.i.chunks_exact_mut(3) {
        t.swap(0, 1);
    }
    o
}
/// Corner normals from the triangles round each corner, larger ones counting for more.
pub fn normals(m: &mut Mesh) {
    let mut n = vec![Vec3::ZERO; m.v.len() / 8];
    for t in m.i.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| at(m, i as usize));
        let k = (b - a).cross(c - a);
        for i in t {
            n[*i as usize] += k;
        }
    }
    for (v, n) in m.v.chunks_exact_mut(8).zip(n) {
        v[3..6].copy_from_slice(&n.normalize_or(Vec3::Y).to_array());
    }
}
fn quads(m: &mut Mesh, w: u32, h: u32, base: u32) {
    for j in 0..h {
        for i in 0..w {
            let a = base + j * (w + 1) + i;
            let (b, c, d) = (a + w + 1, a + w + 2, a + 1);
            m.i.extend([a, b, d, b, c, d]);
        }
    }
}
/// Upright, centred, with both ends closed.
pub fn cylinder(top: f32, bottom: f32, h: f32, round: u32, rows: u32) -> Mesh {
    let mut m = Mesh::default();
    let slope = (bottom - top) / h;
    for j in 0..=rows {
        let v = j as f32 / rows as f32;
        let r = top + (bottom - top) * v;
        for i in 0..=round {
            let (s, c) = (i as f32 / round as f32 * TAU).sin_cos();
            vertex(
                &mut m,
                Vec3::new(r * s, h * (0.5 - v), r * c),
                Vec3::new(s, slope, c).normalize(),
                [0.0; 2],
            );
        }
    }
    quads(&mut m, round, rows, 0);
    for (r, y) in [(top, 1.0f32), (bottom, -1.0)] {
        let n = Vec3::Y * y;
        let o = vertex(&mut m, n * h * 0.5, n, [0.0; 2]);
        for i in 0..=round {
            let (s, c) = (i as f32 / round as f32 * TAU).sin_cos();
            vertex(&mut m, Vec3::new(r * s, h * 0.5 * y, r * c), n, [0.0; 2]);
        }
        for i in 1..=round {
            m.i.extend(if y > 0.0 {
                [o + i, o + i + 1, o]
            } else {
                [o + i + 1, o + i, o]
            });
        }
    }
    m
}
/// A tube `r` thick bent round `arc` of a circle in the x-y plane.
pub fn torus(big: f32, r: f32, around: u32, along: u32, arc: f32) -> Mesh {
    let mut m = Mesh::default();
    for j in 0..=around {
        let (sv, cv) = (j as f32 / around as f32 * TAU).sin_cos();
        for i in 0..=along {
            let (su, cu) = (i as f32 / along as f32 * arc).sin_cos();
            vertex(
                &mut m,
                Vec3::new((big + r * cv) * cu, (big + r * cv) * su, r * sv),
                Vec3::new(cv * cu, cv * su, sv),
                [0.0; 2],
            );
        }
    }
    let w = along + 1;
    for j in 1..=around {
        for i in 1..=along {
            let (a, b) = (w * j + i - 1, w * (j - 1) + i - 1);
            m.i.extend([a, b, a + 1, b, b + 1, a + 1]);
        }
    }
    m
}
/// Turn an outline (distance from the axis, height) round the y axis.
pub fn lathe(p: &[Vec2], round: u32) -> Mesh {
    let edge = |a: Vec2, b: Vec2| Vec2::new(b.y - a.y, a.x - b.x).normalize_or_zero();
    let n: Vec<Vec2> = (0..p.len())
        .map(|j| {
            let back = if j > 0 {
                edge(p[j - 1], p[j])
            } else {
                Vec2::ZERO
            };
            let on = if j + 1 < p.len() {
                edge(p[j], p[j + 1])
            } else {
                Vec2::ZERO
            };
            (back + on).normalize_or(Vec2::Y)
        })
        .collect();
    let mut m = Mesh::default();
    for i in 0..=round {
        let (s, c) = (i as f32 / round as f32 * TAU).sin_cos();
        for (p, n) in p.iter().zip(&n) {
            vertex(
                &mut m,
                Vec3::new(p.x * s, p.y, p.x * c),
                Vec3::new(n.x * s, n.y, n.x * c),
                [0.0; 2],
            );
        }
    }
    let k = p.len() as u32;
    for i in 0..round {
        for j in 0..k - 1 {
            let a = j + i * k;
            let (b, c, d) = (a + k, a + k + 1, a + 1);
            m.i.extend([a, b, d, c, d, b]);
        }
    }
    m
}
/// The cap of a ball down to the angle `down` from its top.
pub fn cap(round: u32, rows: u32, down: f32) -> Mesh {
    let mut m = Mesh::default();
    for j in 0..=rows {
        let (st, ct) = (j as f32 / rows as f32 * down).sin_cos();
        for i in 0..=round {
            let (s, c) = (i as f32 / round as f32 * TAU).sin_cos();
            let p = Vec3::new(-c * st, ct, s * st);
            vertex(&mut m, p, p, [0.0; 2]);
        }
    }
    let w = round + 1;
    for j in 0..rows {
        for i in 0..round {
            let (b, c) = (j * w + i, (j + 1) * w + i);
            let (a, d) = (b + 1, c + 1);
            if j > 0 {
                m.i.extend([a, b, d]);
            }
            if j + 1 < rows || down < PI {
                m.i.extend([b, c, d]);
            }
        }
    }
    m
}
/// A flat sheet facing +z, centred.
pub fn sheet(w: f32, h: f32, nx: u32, ny: u32) -> Mesh {
    let mut m = Mesh::default();
    for j in 0..=ny {
        for i in 0..=nx {
            let p = Vec3::new(
                (i as f32 / nx as f32 - 0.5) * w,
                (0.5 - j as f32 / ny as f32) * h,
                0.0,
            );
            vertex(&mut m, p, Vec3::Z, [0.0; 2]);
        }
    }
    quads(&mut m, nx, ny, 0);
    m
}
/// Add `g` to `m`, moved by `t`, made of material `kind`.
pub fn weld(m: &mut Mesh, g: &Mesh, t: Mat4, kind: f32) {
    let b = (m.v.len() / 8) as u32;
    let n = Mat3::from_mat4(t).inverse().transpose();
    for v in g.v.chunks_exact(8) {
        let p = t.transform_point3(Vec3::new(v[0], v[1], v[2]));
        let q = (n * Vec3::new(v[3], v[4], v[5])).normalize_or(Vec3::Y);
        vertex(m, p, q, [kind, 1.0]);
    }
    m.i.extend(g.i.iter().map(|i| i + b));
}
