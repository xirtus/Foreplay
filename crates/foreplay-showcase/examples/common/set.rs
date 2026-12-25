//! Things built for photographs: turned, bent, laid and walled, none of them
//! perfectly straight.
use super::photo::{Scene, Stuff, noise};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_showcase::mesh::{Vertex, mat};
use foreplay_showcase::play::DynDraw;
use std::f32::consts::{PI, TAU};

pub const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

pub const STEEL: Vec3 = v(0.62, 0.61, 0.59);
pub const BRASS: Vec3 = v(0.80, 0.58, 0.28);
pub const OAK: Vec3 = v(0.34, 0.17, 0.075);
pub const WALNUT: Vec3 = v(0.16, 0.075, 0.036);

/// Skin, shirt or trousers, as `play::skin` packs them for the shader.
pub fn colour(v: &Vertex) -> (Vec3, Stuff) {
    if v.mat != mat::PERSON_SKIN {
        let stuff = match v.mat {
            mat::GLOSS_PAINT => Stuff::Solid {
                rough: 0.10,
                coat: 1.0,
            },
            _ => Stuff::Solid {
                rough: 0.75,
                coat: 0.7,
            },
        };
        return (Vec3::new(v.color[0], v.color[1], v.color[2]), stuff);
    }
    let part = |w: f32, at: u32, bits: u32| {
        ((w as u32 >> at) & ((1 << bits) - 1)) as f32 / ((1u32 << bits) - 1) as f32
    };
    let dye = |w: f32| Vec3::new(part(w, 0, 8), part(w, 8, 8), part(w, 16, 8)).powf(2.0);
    let (cloth, lower) = (part(v.color[3], 0, 5), part(v.color[3], 5, 5));
    let woven = Stuff::Solid {
        rough: 0.8,
        coat: 0.6,
    };
    if cloth < 0.5 {
        (dye(v.aux), Stuff::Skin)
    } else if lower < 0.5 {
        (dye(v.wind), woven)
    } else {
        (dye(v.ao), woven)
    }
}

pub struct Set {
    pub scene: Scene,
}

impl Set {
    pub fn person(&mut self, draws: &[DynDraw]) {
        for d in draws {
            let vs = &d.mesh.vertices;
            let looks: Vec<(Vec3, Stuff)> = vs.iter().map(colour).collect();
            let at: Vec<Vec3> = vs
                .iter()
                .map(|v| d.model.transform_point3(v.pos.into()))
                .collect();
            let n: Vec<Vec3> = vs
                .iter()
                .map(|v| {
                    d.model
                        .transform_vector3(v.normal.into())
                        .normalize_or(Vec3::Y)
                })
                .collect();
            let c: Vec<Vec3> = looks.iter().map(|l| l.0).collect();
            self.scene.add(
                &at,
                &n,
                &c,
                d.mesh.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]),
                |i| looks[i as usize].1,
            );
        }
    }

    /// A skin over rows of points; normals come from the neighbours.
    pub fn sheet(
        &mut self,
        rows: usize,
        cols: usize,
        round: bool,
        c: Vec3,
        stuff: Stuff,
        at: impl Fn(usize, usize) -> Vec3,
    ) {
        let p: Vec<Vec3> = (0..rows * cols).map(|i| at(i / cols, i % cols)).collect();
        let next = |s: usize| {
            if round {
                (s + 1) % cols
            } else {
                (s + 1).min(cols - 1)
            }
        };
        let mut n = vec![Vec3::ZERO; p.len()];
        let mut tris = vec![];
        for r in 0..rows - 1 {
            for s in 0..if round { cols } else { cols - 1 } {
                let [a, b, c, d] = [
                    r * cols + s,
                    r * cols + next(s),
                    (r + 1) * cols + s,
                    (r + 1) * cols + next(s),
                ];
                for t in [[a, c, b], [b, c, d]] {
                    let f = (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
                    t.iter().for_each(|i| n[*i] += f);
                    tris.push(t.map(|i| i as u32));
                }
            }
        }
        // The outside is where the light has to come in.
        let volume: f32 = tris
            .iter()
            .map(|t: &[u32; 3]| {
                let [a, b, c] = t.map(|i| p[i as usize] - p[0]);
                a.dot(b.cross(c))
            })
            .sum();
        if round && volume < 0.0 {
            tris.iter_mut().for_each(|t| t.swap(1, 2));
            n.iter_mut().for_each(|n| *n = -*n);
        }
        let n: Vec<Vec3> = n.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect();
        self.scene
            .add(&p, &n, &vec![c; p.len()], tris.into_iter(), |_| stuff);
    }

    /// Turned on a lathe about `at`: radius and height, corners rounded by
    /// `r`; `wide` squeezes it across and deep.
    pub fn turned(
        &mut self,
        at: Vec3,
        turn: Quat,
        wide: [f32; 2],
        profile: &[(f32, f32)],
        r: f32,
        c: Vec3,
        stuff: Stuff,
    ) {
        let line = rounded(profile, r);
        self.sheet(line.len(), 72, true, c, stuff, |i, s| {
            let a = s as f32 / 72.0 * TAU;
            at + turn
                * v(
                    a.sin() * line[i].0 * wide[0],
                    line[i].1,
                    a.cos() * line[i].0 * wide[1],
                )
        });
    }

    /// A block with rounded edges, a hair out of true.
    pub fn block(&mut self, lo: Vec3, hi: Vec3, r: f32, c: Vec3, stuff: Stuff) {
        let (m, h) = (lo.midpoint(hi), (hi - lo) * 0.5);
        let r = r.min(h.min_element() * 0.98);
        let wear = |p: Vec3| p + Vec3::splat(0.35 * r) * (noise(p * 23.0) - 0.5);
        let steps = [0.0f32, 0.25, 0.5, 0.75, 1.0];
        let ring: Vec<(f32, f32)> = (0..4)
            .flat_map(|q| {
                steps.map(|s| ((q as f32 + s) * PI * 0.5, q)).map(|(a, q)| {
                    let corner = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)][q as usize];
                    (
                        corner.0 * (h.x - r) + r * a.cos(),
                        corner.1 * (h.z - r) + r * a.sin(),
                    )
                })
            })
            .collect();
        // From the middle of the bottom, round the edge, up, and over.
        let mut up = vec![(0.0, -h.y, 0.0)];
        up.extend(steps.iter().map(|s| {
            let a = s * PI * 0.5;
            (1.0, -h.y + r - r * a.cos(), r * a.sin() - r)
        }));
        up.extend(steps.iter().map(|s| {
            let a = s * PI * 0.5;
            (1.0, h.y - r + r * a.sin(), r * a.cos() - r)
        }));
        up.push((0.0, h.y, 0.0));
        self.sheet(up.len(), ring.len(), true, c, stuff, |i, s| {
            let (k, y, inset) = up[i];
            let (x, z) = ring[ring.len() - 1 - s];
            // Inwards by the rounding.
            let f = |a: f32, h: f32| a * (h + inset).max(0.0) / h;
            wear(m + v(f(x, h.x) * k, y, f(z, h.z) * k))
        });
    }

    /// A pipe along points.
    pub fn pipe(&mut self, way: &[Vec3], r: f32, c: Vec3, stuff: Stuff) {
        let n = way.len();
        let ahead = |i: usize| (way[(i + 1).min(n - 1)] - way[i.saturating_sub(1)]).normalize();
        let side = ahead(0).any_orthonormal_vector();
        self.sheet(n + 2, 20, true, c, stuff, |i, s| {
            let k = i.clamp(1, n) - 1;
            let d = ahead(k);
            let x = side.reject_from_normalized(d).normalize();
            let a = s as f32 / 20.0 * TAU;
            way[k]
                + (x * a.cos() + d.cross(x) * a.sin()) * if i == 0 || i == n + 1 { 0.0 } else { r }
        });
    }

    /// Slabs with open joints, each lying a little its own way.
    pub fn paving(&mut self, size: Vec3, c: Vec3, stuff: Stuff, [x, z]: [i32; 2]) {
        for i in -x..=x {
            for k in -z..=z {
                let odd = if k.rem_euclid(2) == 0 { 0.5 } else { 0.0 };
                let m = v((i as f32 + odd) * size.x, 0.0, k as f32 * size.z + 0.13);
                let own = noise(v(i as f32 * 7.7, 0.0, k as f32 * 3.1));
                let h = v(size.x * 0.5 - 0.003, 0.0, size.z * 0.5 - 0.003);
                self.block(
                    m - h - Vec3::Y * size.y,
                    m + h - Vec3::Y * 0.002 * own,
                    0.007,
                    c * (0.82 + 0.36 * own),
                    stuff,
                );
            }
        }
        self.block(
            v(-14.0, -0.3, -14.0),
            v(14.0, -0.012, 14.0),
            0.01,
            v(0.05, 0.045, 0.04),
            Stuff::Solid {
                rough: 0.9,
                coat: 0.3,
            },
        );
    }

    /// Courses of stone across the view, facing back along `out`.
    pub fn wall(&mut self, at: Vec3, along: Vec3, long: f32, high: f32, c: Vec3) {
        let (dy, dx) = (0.26, 0.58);
        let out = along.cross(Vec3::Y);
        let turn = Quat::from_mat3(&Mat3::from_cols(along, Vec3::Y, out));
        for r in 0..(high / dy) as i32 {
            let n = (long / dx) as i32;
            for i in -n / 2..=n / 2 {
                let own = noise(v(i as f32 * 5.3, r as f32 * 9.1, 2.0));
                let x = (i as f32 + if r % 2 == 0 { 0.5 } else { 0.0 }) * dx;
                let first = self.scene_len();
                self.block(
                    v(x - dx * 0.5 + 0.005, r as f32 * dy + 0.005, -0.2),
                    v(
                        x + dx * 0.5 - 0.005,
                        (r + 1) as f32 * dy - 0.005,
                        0.014 * own,
                    ),
                    0.014,
                    c * (0.75 + 0.5 * own),
                    Stuff::Stone,
                );
                self.scene.place(first, at, turn);
            }
        }
        let first = self.scene_len();
        self.block(
            v(-long * 0.5, 0.0, -0.25),
            v(long * 0.5, high, -0.02),
            0.01,
            c * 0.55,
            Stuff::Stone,
        );
        self.scene.place(first, at, turn);
    }

    pub fn scene_len(&self) -> usize {
        self.scene.len()
    }
}

/// A line of points with its corners rounded.
pub fn rounded(line: &[(f32, f32)], r: f32) -> Vec<(f32, f32)> {
    let p: Vec<Vec3> = line.iter().map(|p| v(p.0, p.1, 0.0)).collect();
    let mut out = vec![line[0]];
    for w in p.windows(3) {
        let (a, b) = ((w[0] - w[1]), (w[2] - w[1]));
        let k = r.min(a.length() * 0.45).min(b.length() * 0.45);
        let (from, to) = (w[1] + a.normalize() * k, w[1] + b.normalize() * k);
        for i in 0..=6 {
            let t = i as f32 / 6.0;
            let q = from.lerp(w[1], t).lerp(w[1].lerp(to, t), t);
            out.push((q.x, q.y));
        }
    }
    out.push(*line.last().unwrap());
    out
}
