//! Things built for photographs: turned, bent, laid and walled, none of them
//! perfectly straight.
use super::photo::{Scene, Stuff, noise};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_showcase::mesh::{Vertex, mat};
use foreplay_showcase::play::DynDraw;
pub use foreplay_showcase::play::things::Build;
use rayon::prelude::*;

pub const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Skin, shirt or trousers, as `play::skin` packs them for the shader.
pub fn colour(v: &Vertex) -> (Vec3, Stuff) {
    if v.mat != mat::PERSON_SKIN {
        let stuff = match v.mat {
            mat::GLOSS_PAINT => Stuff::Solid {
                rough: 0.10,
                coat: 1.0,
            },
            // Hair: little of what gets in comes out again.
            _ => Stuff::Solid {
                rough: 0.42,
                coat: 0.30,
            },
        };
        let mut c = Vec3::new(v.color[0], v.color[1], v.color[2]);
        // An iris lies deep behind the cornea and under the lids: less light
        // gets there and back than from the white of the eye.
        if v.mat == mat::GLOSS_PAINT && c.max_element() < 0.35 {
            c *= 0.4;
        }
        if v.mat != mat::GLOSS_PAINT {
            c *= 0.6;
        }
        return (c, stuff);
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

/// Flat strips of hair catch the light as round strands do, each a little
/// darker or lighter and turned its own way: without that, a head of black hair
/// under a lamp is one smooth patch that looks bare.
pub(crate) fn strands(at: &[Vec3], n: &mut [Vec3], c: &mut [Vec3], tris: &[u32]) {
    let pairs = at.len() / 2;
    if pairs == 0 {
        return;
    }
    let mut goes_on = vec![false; pairs + 1];
    tris.chunks_exact(6).for_each(|t| goes_on[t[0] as usize / 2 + 1] = true);
    if pairs < 4096 {
        let (mut lean, mut tone) = (0.0, 1.0);
        for i in 0..pairs {
            if !goes_on[i] {
                let root = at[2 * i] * 9000.0;
                lean = 1.1 * (noise(root) - 0.5);
                tone = 0.45 + 1.0 * noise(root + Vec3::splat(31.0));
            }
            let side = (at[2 * i + 1] - at[2 * i]).normalize_or(Vec3::X);
            for (k, s) in [(2 * i, -0.8), (2 * i + 1, 0.8)] {
                n[k] = (n[k] + side * (s + lean)).normalize_or(n[k]);
                c[k] *= tone;
            }
        }
        return;
    }
    // Partition into contiguous strand-aligned chunks so parallel execution is bit-identical.
    let target = (pairs / 32).max(512);
    let mut cuts = vec![0usize];
    let mut next_cut = target;
    for i in 1..pairs {
        if i >= next_cut && !goes_on[i] {
            cuts.push(i);
            next_cut = i + target;
        }
    }
    cuts.push(pairs);

    let mut n_rem = &mut n[..pairs * 2];
    let mut c_rem = &mut c[..pairs * 2];
    let mut slices: Vec<(usize, usize, &mut [Vec3], &mut [Vec3])> = Vec::with_capacity(cuts.len() - 1);
    for w in cuts.windows(2) {
        let len = (w[1] - w[0]) * 2;
        let (ns, n_rest) = n_rem.split_at_mut(len);
        let (cs, c_rest) = c_rem.split_at_mut(len);
        n_rem = n_rest;
        c_rem = c_rest;
        slices.push((w[0], w[1], ns, cs));
    }
    slices.into_par_iter().for_each(|(p0, p1, n_sl, c_sl)| {
        let (mut lean, mut tone) = (0.0, 1.0);
        for i in p0..p1 {
            if !goes_on[i] {
                let root = at[2 * i] * 9000.0;
                lean = 1.1 * (noise(root) - 0.5);
                tone = 0.45 + 1.0 * noise(root + Vec3::splat(31.0));
            }
            let side = (at[2 * i + 1] - at[2 * i]).normalize_or(Vec3::X);
            let local = (i - p0) * 2;
            for (k, s) in [(local, -0.8), (local + 1, 0.8)] {
                n_sl[k] = (n_sl[k] + side * (s + lean)).normalize_or(n_sl[k]);
                c_sl[k] *= tone;
            }
        }
    });
}

pub struct Set {
    pub scene: Scene,
}

impl Build for Set {
    fn add(&mut self, at: &[Vec3], normals: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], stuff: Stuff) {
        self.scene.add(at, normals, colours, tris.iter().copied(), |_| stuff);
    }
}

impl Set {
    pub fn person(&mut self, draws: &[DynDraw]) {
        for d in draws {
            let vs = &d.mesh.vertices;
            let indices = &d.mesh.indices;
            if vs.is_empty() || indices.len() < 3 {
                continue;
            }
            let is_hair = vs.first().is_some_and(|v| v.mat != mat::PERSON_SKIN && v.mat != mat::GLOSS_PAINT);
            let model = d.model;
            if !is_hair && indices.len() < vs.len() {
                // Skip transforming unused vertices (e.g. body skin hidden under clothes).
                let mut used = vec![false; vs.len()];
                for &idx in indices {
                    used[idx as usize] = true;
                }
                let mut at = vec![Vec3::ZERO; vs.len()];
                let mut n = vec![Vec3::Y; vs.len()];
                let mut c = vec![Vec3::ZERO; vs.len()];
                let mut stuffs = vec![Stuff::Skin; vs.len()];
                if vs.len() > 2048 {
                    at.par_iter_mut()
                        .zip(n.par_iter_mut())
                        .zip(c.par_iter_mut())
                        .zip(stuffs.par_iter_mut())
                        .enumerate()
                        .for_each(|(i, (((a, no), co), st))| {
                            if used[i] {
                                let vtx = &vs[i];
                                let (col, stuff) = colour(vtx);
                                *a = model.transform_point3(vtx.pos.into());
                                *no = model.transform_vector3(vtx.normal.into()).normalize_or(Vec3::Y);
                                *co = col;
                                *st = stuff;
                            }
                        });
                } else {
                    for i in 0..vs.len() {
                        if used[i] {
                            let vtx = &vs[i];
                            let (col, stuff) = colour(vtx);
                            at[i] = model.transform_point3(vtx.pos.into());
                            n[i] = model.transform_vector3(vtx.normal.into()).normalize_or(Vec3::Y);
                            c[i] = col;
                            stuffs[i] = stuff;
                        }
                    }
                }
                self.scene.add_indexed_par(&at, &n, &c, indices, |i| stuffs[i as usize]);
                continue;
            }
            let (at, mut n, mut c, stuffs): (Vec<Vec3>, Vec<Vec3>, Vec<Vec3>, Vec<Stuff>) = if vs.len() > 2048 {
                let mut at = vec![Vec3::ZERO; vs.len()];
                let mut n = vec![Vec3::Y; vs.len()];
                let mut c = vec![Vec3::ZERO; vs.len()];
                let mut stuffs = vec![Stuff::Skin; vs.len()];
                at.par_iter_mut()
                    .zip(n.par_iter_mut())
                    .zip(c.par_iter_mut())
                    .zip(stuffs.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (((a, no), co), st))| {
                        let vtx = &vs[i];
                        let (col, stuff) = colour(vtx);
                        *a = model.transform_point3(vtx.pos.into());
                        *no = model.transform_vector3(vtx.normal.into()).normalize_or(Vec3::Y);
                        *co = col;
                        *st = stuff;
                    });
                (at, n, c, stuffs)
            } else {
                let mut at = Vec::with_capacity(vs.len());
                let mut n = Vec::with_capacity(vs.len());
                let mut c = Vec::with_capacity(vs.len());
                let mut stuffs = Vec::with_capacity(vs.len());
                for vtx in vs {
                    let (col, stuff) = colour(vtx);
                    at.push(model.transform_point3(vtx.pos.into()));
                    n.push(model.transform_vector3(vtx.normal.into()).normalize_or(Vec3::Y));
                    c.push(col);
                    stuffs.push(stuff);
                }
                (at, n, c, stuffs)
            };
            if is_hair {
                strands(&at, &mut n, &mut c, indices);
            }
            self.scene.add_indexed_par(&at, &n, &c, indices, |i| stuffs[i as usize]);
        }
    }

    /// Slabs with open joints, each lying a little its own way.
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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

