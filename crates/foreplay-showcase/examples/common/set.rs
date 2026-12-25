//! Things built for photographs: turned, bent, laid and walled, none of them
//! perfectly straight.
use super::photo::{Scene, Stuff, noise};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_showcase::mesh::{Vertex, mat};
use foreplay_showcase::play::DynDraw;
pub use foreplay_showcase::play::things::Build;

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
fn strands(at: &[Vec3], n: &mut [Vec3], c: &mut [Vec3], tris: &[u32]) {
    let mut goes_on = vec![false; at.len() / 2 + 1];
    tris.chunks_exact(6).for_each(|t| goes_on[t[0] as usize / 2 + 1] = true);
    let (mut lean, mut tone) = (0.0, 1.0);
    for i in 0..at.len() / 2 {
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
            let looks: Vec<(Vec3, Stuff)> = vs.iter().map(colour).collect();
            let at: Vec<Vec3> = vs
                .iter()
                .map(|v| d.model.transform_point3(v.pos.into()))
                .collect();
            let mut n: Vec<Vec3> = vs
                .iter()
                .map(|v| {
                    d.model
                        .transform_vector3(v.normal.into())
                        .normalize_or(Vec3::Y)
                })
                .collect();
            let mut c: Vec<Vec3> = looks.iter().map(|l| l.0).collect();
            if vs.first().is_some_and(|v| v.mat != mat::PERSON_SKIN && v.mat != mat::GLOSS_PAINT) {
                strands(&at, &mut n, &mut c, &d.mesh.indices);
            }
            self.scene.add(
                &at,
                &n,
                &c,
                d.mesh.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]),
                |i| looks[i as usize].1,
            );
        }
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

