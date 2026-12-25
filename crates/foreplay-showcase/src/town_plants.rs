// SPDX-License-Identifier: GPL-3.0-only
//! The plants of the towns: window boxes, pots, climbers, pergolas, lemon trees and the creepers
//! on the cliffs. This file says where leaves and flowers hang; Flora's
//! [`spray`](foreplay_flora::garden::spray) grows them, every leaf a real one.
//! Each comes in steps of detail, as the trees do.

use crate::mesh::{Mesh, Rng, Vertex, mat};
use crate::trees::{SMOOTH, Steps};
use bevy_math::{Vec2, Vec3};
use foreplay_flora::garden::spray::{self, Patch, Sprig, fruit, rosette};
use foreplay_flora::garden::{LandLod, LandMesh, Tissue};
use std::f32::consts::TAU;

const LODS: [LandLod; 4] = [LandLod::Near, LandLod::Middle, LandLod::Far, LandLod::Distant];
/// Things of a hand's size are not seen from farther than this.
const GONE_M: f32 = 140.0;

/// Grows all steps of a plant. `from` says where each begins; small things end at [`GONE_M`].
fn steps(from: [f32; 4], small: bool, grow: impl Fn(LandLod) -> LandMesh) -> Steps {
    let mut out: Steps = from.into_iter().zip(LODS).map(|(d, lod)| (d, bake(&grow(lod)))).collect();
    if small {
        out.push((GONE_M, Mesh::default()));
    }
    out
}

fn bake(m: &LandMesh) -> Mesh {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for v in &m.vertices {
        (lo, hi) = (lo.min(v.position[1]), hi.max(v.position[1]));
    }
    let vertices = m.vertices.iter().map(|v| {
        let wood = v.tissue == Tissue::Wood;
        Vertex {
            pos: v.position,
            normal: v.normal,
            uv: v.leaf,
            color: [v.color[0], v.color[1], v.color[2], 1.0],
            mat: if wood { mat::BARK } else { mat::LEAF },
            aux: if wood { SMOOTH } else { v.glow },
            wind: if wood { 0.0 } else { 0.10 + 0.25 * v.leaf[1] },
            ao: 0.75 + 0.25 * (v.position[1] - lo) / (hi - lo).max(1e-3),
        }
    });
    Mesh { vertices: vertices.collect(), indices: m.indices.clone() }
}

/// A round stem through `pts`, each with its radius.
fn stem(out: &mut LandMesh, pts: &[(Vec3, f32)], colour: Vec3, lod: LandLod) {
    let sides = [7, 5, 3, 3][lod as usize];
    spray::stem(out, pts, colour, sides);
}

fn patch(at: Vec3, facing: Vec3, size: Vec3, metre: f32) -> Patch {
    Patch { at, facing, up: Vec3::Y, size, metre, thick: 1.0, bloom: 1.0 }
}

const WOOD: Vec3 = Vec3::new(0.12, 0.092, 0.066);

/// Petunias and geraniums in a box 1 m long, spilling over its front.
pub fn box_flowers(seed: u64) -> Steps {
    steps([0.0, 9.0, 24.0, 60.0], true, |lod| {
        let mut m = LandMesh::default();
        let mut rng = Rng::new(seed);
        for k in 0..5 {
            let x = -0.40 + 0.2 * k as f32 + rng.range(-0.03, 0.03);
            let kind = if (k + seed as usize) % 2 == 0 { Sprig::Geranium } else { Sprig::Petunia };
            let high = rng.range(0.20, 0.30);
            Patch { thick: 1.1, ..patch(Vec3::new(x, 0.18 + high * 0.42, 0.12), Vec3::new(rng.range(-0.2, 0.2), 0.75, 1.0), Vec3::new(0.27, high, 0.10), 1.0) }.fill(&mut m, kind, seed + k as u64, lod);
            // what hangs over the edge
            let long = rng.range(0.12, 0.30);
            patch(Vec3::new(x + rng.range(-0.05, 0.05), 0.20 - long * 0.5, 0.225), Vec3::new(0.0, 0.25, 1.0), Vec3::new(0.20, long, 0.06), 1.0).fill(&mut m, kind, seed + 50 + k as u64, lod);
        }
        m
    })
}

/// A dome of leaves round a point, in a ring of patches and one on top.
#[allow(clippy::too_many_arguments)]
fn dome(m: &mut LandMesh, kind: Sprig, seed: u64, lod: LandLod, mid: Vec3, wide: f32, high: f32, thick: f32) {
    let mut rng = Rng::new(seed);
    let around = 5;
    for k in 0..around {
        let a = (k as f32 + rng.range(-0.2, 0.2)) / around as f32 * TAU;
        let away = Vec3::new(a.cos(), 0.0, a.sin());
        let size = Vec3::new(wide * 1.25, high * rng.range(0.9, 1.15), wide * 0.35);
        Patch { thick, ..patch(mid + away * wide * 0.55, away + Vec3::Y * 0.35, size, 1.0) }.fill(m, kind, seed + k, lod);
    }
    let top = patch(mid + Vec3::Y * high * 0.42, Vec3::Y + Vec3::X * 0.05, Vec3::new(wide * 1.35, wide * 1.35, high * 0.2), 1.0);
    Patch { thick, up: Vec3::Z, ..top }.fill(m, kind, seed + 9, lod);
}

/// A geranium in its pot, foot at the soil.
pub fn geranium(seed: u64) -> Steps {
    steps([0.0, 8.0, 22.0, 55.0], true, |lod| {
        let mut m = LandMesh::default();
        dome(&mut m, Sprig::Geranium, seed, lod, Vec3::Y * 0.16, 0.17, 0.24, 0.9);
        m
    })
}

/// Basil and the like.
pub fn herb(seed: u64) -> Steps {
    steps([0.0, 7.0, 18.0, 45.0], true, |lod| {
        let mut m = LandMesh::default();
        dome(&mut m, Sprig::Herb, seed, lod, Vec3::Y * 0.13, 0.12, 0.22, 1.1);
        m
    })
}

/// A petunia that spills over the edge of its pot.
pub fn trailing(seed: u64) -> Steps {
    steps([0.0, 8.0, 22.0, 55.0], true, |lod| {
        let mut m = LandMesh::default();
        dome(&mut m, Sprig::Petunia, seed, lod, Vec3::Y * 0.06, 0.15, 0.14, 1.0);
        let mut rng = Rng::new(seed);
        for k in 0..5u64 {
            let a = (k as f32 + rng.f() * 0.6) / 5.0 * TAU;
            let away = Vec3::new(a.cos(), 0.0, a.sin());
            let long = rng.range(0.12, 0.34);
            patch(away * 0.20 - Vec3::Y * long * 0.42, away + Vec3::Y * 0.2, Vec3::new(0.17, long, 0.05), 1.0).fill(&mut m, Sprig::Petunia, seed + 20 + k, lod);
        }
        m
    })
}

/// Bougainvillea up a wall: trunk, two leaders, a mat at the top that spills over and hangs.
/// One unit high (it is drawn about 4.5 m high), +z off the wall.
pub fn bougain_drape(seed: u64) -> Steps {
    const METRE: f32 = 1.0 / 4.5;
    steps([0.0, 8.0, 28.0, 90.0], false, |lod| {
        let mut rng = Rng::new(seed);
        let mut m = LandMesh::default();
        let trunk: Vec<_> = (0..8)
            .map(|i| {
                let t = i as f32 / 7.0;
                let at = Vec3::new(0.030 * (t * 7.0).sin(), t * 0.60 - 0.01, 0.030 + 0.012 * (t * 9.0).cos());
                (at, 0.013 - 0.005 * t)
            })
            .collect();
        stem(&mut m, &trunk, WOOD, lod);
        for s in [-1.0_f32, 1.0] {
            let leader: Vec<_> = (0..6)
                .map(|i| {
                    let t = i as f32 / 5.0;
                    (Vec3::new(s * t * 0.33 + 0.02 * (t * 8.0 + s).sin(), 0.42 + t * 0.48 - 0.12 * t * t, 0.032), 0.0075 * (1.0 - 0.6 * t))
                })
                .collect();
            stem(&mut m, &leader, WOOD, lod);
        }
        for k in 0..11u64 {
            let x = -0.40 + 0.08 * k as f32 + rng.range(-0.03, 0.03);
            let y = 0.84 + rng.range(-0.08, 0.08) - 0.75 * x * x;
            let size = Vec3::new(rng.range(0.20, 0.30), rng.range(0.24, 0.36), rng.range(0.05, 0.11));
            Patch { bloom: rng.range(0.5, 1.5), ..patch(Vec3::new(x, y, 0.03), Vec3::new(rng.range(-0.3, 0.3), 0.3, 1.0), size, METRE) }.fill(&mut m, Sprig::Bougainvillea, seed + k, lod);
        }
        // sprays that hang down in front
        for k in 0..9u64 {
            let x = rng.range(-0.43, 0.43);
            let long = rng.range(0.14, 0.32);
            let at = Vec3::new(x, rng.range(0.66, 0.80) - long * 0.5, rng.range(0.05, 0.11));
            Patch { bloom: 1.6, thick: 0.8, ..patch(at, Vec3::new(rng.range(-0.3, 0.3), 0.1, 1.0), Vec3::new(rng.range(0.07, 0.12), long, 0.035), METRE) }.fill(&mut m, Sprig::Bougainvillea, seed + 40 + k, lod);
        }
        m
    })
}

/// A flowering roof on pergola rafters: 1 by 1 m, sprays hanging at its edges.
pub fn pergola_canopy(seed: u64) -> Steps {
    canopy(seed, Sprig::Bougainvillea, 0.10)
}

/// Vine over a pergola with bunches of grapes under it.
pub fn vine_canopy(seed: u64) -> Steps {
    canopy(seed, Sprig::Vine, 0.09)
}

fn canopy(seed: u64, kind: Sprig, deep: f32) -> Steps {
    steps([0.0, 12.0, 34.0, 95.0], false, |lod| {
        let mut rng = Rng::new(seed);
        let mut m = LandMesh::default();
        for k in 0..4 {
            // canes from rafter to rafter
            let z = -0.38 + 0.25 * k as f32;
            let bend = rng.range(-0.08, 0.08);
            let cane: Vec<_> = (0..5).map(|i| { let t = i as f32 / 4.0; (Vec3::new(t * 1.06 - 0.53, 0.018 + 0.02 * (t * 9.0).sin(), z + bend * (t * 5.0).sin()), 0.010) }).collect();
            stem(&mut m, &cane, WOOD, lod);
        }
        let top = patch(Vec3::Y * 0.02, Vec3::Y, Vec3::new(1.16, 1.16, deep), 1.0);
        Patch { up: Vec3::Z, thick: 1.25, ..top }.fill(&mut m, kind, seed, lod);
        for k in 0..7u64 {
            let a = (rng.f() * 4.0).floor() * TAU / 4.0;
            let away = Vec3::new(a.cos().round(), 0.0, a.sin().round());
            let along = Vec3::new(-away.z, 0.0, away.x);
            let long = rng.range(0.14, 0.36);
            let at = away * 0.50 + along * rng.range(-0.45, 0.45) - Vec3::Y * long * 0.45;
            Patch { bloom: 1.4, thick: 0.75, ..patch(at, away, Vec3::new(0.20, long, 0.06), 1.0) }.fill(&mut m, kind, seed + 10 + k, lod);
        }
        if kind == Sprig::Vine && lod < LandLod::Distant {
            for _ in 0..3 {
                let top = Vec3::new(rng.range(-0.4, 0.4), -0.03, rng.range(-0.4, 0.4));
                let berries = [46, 20, 7][lod as usize];
                for k in 0..berries {
                    let t = (k as f32 + 0.5) / berries as f32;
                    let r = 0.044 * (1.0 - t).powf(0.55) * (0.6 + 0.4 * rng.f());
                    let a = k as f32 * 2.399_963;
                    let at = top + Vec3::new(a.cos() * r, -0.02 - t * 0.17, a.sin() * r);
                    let c = Vec3::new(0.055, 0.014, 0.060).lerp(Vec3::new(0.09, 0.07, 0.10), rng.f() * 0.7);
                    let size = 0.0095 * (46.0 / berries as f32).cbrt();
                    fruit(&mut m, at, size, 1.12, -Vec3::Y, c, if lod == LandLod::Near { LandLod::Middle } else { LandLod::Far });
                }
            }
        }
        m
    })
}

/// A lemon tree for a pot, 2 m high.
pub fn lemon_tree(seed: u64) -> Steps {
    steps([0.0, 11.0, 30.0, 80.0], false, |lod| {
        let mut rng = Rng::new(seed);
        let mut m = LandMesh::default();
        let fork = Vec3::new(0.015, 0.92, 0.01);
        stem(&mut m, &[(-Vec3::Y * 0.03, 0.047), (Vec3::new(0.025, 0.4, 0.0), 0.037), (fork, 0.034)], WOOD * 1.2, lod);
        let mid = Vec3::new(0.0, 1.45, 0.0);
        for k in 0..11u64 {
            let y = 1.0 - 1.7 * (k as f32 + 0.5) / 11.0;
            let a = k as f32 * 2.399_963 + rng.range(-0.2, 0.2);
            let flat = (1.0 - y * y).sqrt();
            let d = Vec3::new(a.cos() * flat, y, a.sin() * flat);
            let reach = rng.range(0.34, 0.48);
            let at = mid + d * reach;
            stem(&mut m, &[(fork, 0.020), (fork.lerp(at, 0.5) + Vec3::Y * 0.05, 0.012), (at, 0.006)], WOOD * 1.2, lod);
            Patch { thick: 1.1, up: if d.y.abs() > 0.8 { Vec3::Z } else { Vec3::Y }, ..patch(at - d * 0.05, d + Vec3::Y * 0.2, Vec3::new(rng.range(0.42, 0.56), rng.range(0.40, 0.52), 0.17), 1.0) }.fill(&mut m, Sprig::Citrus, seed + k, lod);
        }
        if lod < LandLod::Distant {
            for _ in 0..15 {
                let d = Vec3::new(rng.range(-1.0, 1.0), rng.range(-0.75, 0.55), rng.range(-1.0, 1.0)).normalize();
                let c = Vec3::new(0.72, 0.47, 0.025).lerp(Vec3::new(0.42, 0.44, 0.04), rng.f().powi(3));
                fruit(&mut m, mid + d * rng.range(0.50, 0.60), 0.029, 1.45, -Vec3::Y + d * 0.3, c, lod);
            }
        }
        m
    })
}

/// Agave of a pot or a garden.
pub fn agave(seed: u64) -> Steps {
    steps([0.0, 9.0, 28.0, 70.0], true, |lod| rosette(seed, if lod >= LandLod::Far { 16 } else { 28 }, 0.55, 0.0, Vec3::new(0.115, 0.195, 0.150), lod))
}

/// Houseleek on steps and walls.
pub fn succulent(seed: u64) -> Steps {
    steps([0.0, 5.0, 14.0, 35.0], true, |lod| rosette(seed, if lod >= LandLod::Far { 12 } else { 26 }, 0.10, 0.9, Vec3::new(0.150, 0.235, 0.135), lod))
}

/// One ivy leaf on its stalk, one unit long, standing off the wall along +z with its tip up.
pub fn ivy_leaf(young: bool) -> Steps {
    let grow = |lod: LandLod| {
        let mut m = LandMesh::default();
        let lift = if young { 0.42 } else { 0.32 };
        if lod < LandLod::Far {
            stem(&mut m, &[(Vec3::ZERO, 0.022), (Vec3::new(0.0, -0.34, lift * 0.7), 0.016), (Vec3::new(0.0, -0.36, lift), 0.014)], Vec3::new(0.10, 0.12, 0.04), LandLod::Distant);
        }
        let c = if young { Vec3::new(0.055, 0.140, 0.030) } else { Vec3::new(0.024, 0.080, 0.022) };
        spray::leaf(&mut m, Sprig::Ivy, lod, Vec3::new(0.0, -0.36, lift), Vec3::Z, Vec3::Y, [0.92, 0.46], c);
        m
    };
    vec![(0.0, bake(&grow(LandLod::Near))), (16.0, bake(&grow(LandLod::Far)))]
}

/// Creepers over the lip of a cliff: a curtain `size` wide and high, hanging from the origin.
pub fn cliff_vines(seed: u64, size: Vec2) -> Steps {
    steps([0.0, 16.0, 45.0, 120.0], false, |lod| {
        let mut rng = Rng::new(seed);
        let mut m = LandMesh::default();
        let strands = (size.x * 2.4) as usize;
        for k in 0..strands {
            let x = (k as f32 + rng.range(0.1, 0.9)) / strands as f32 - 0.5;
            // long ones in the middle, no two alike
            let long = size.y * rng.range(0.35, 1.0) * (1.0 - 1.4 * x * x);
            let off = rng.range(0.12, 0.45);
            let at = |t: f32| Vec3::new(x * size.x + 0.12 * (t * 5.0 + k as f32).sin(), -long * t, off + 0.4 * t * t);
            let rope: Vec<_> = (0..=8).map(|i| { let t = i as f32 / 8.0; (at(t), 0.014 * (1.0 - 0.8 * t)) }).collect();
            stem(&mut m, &rope, WOOD, lod);
            let parts = (long / 1.1).ceil().max(1.0) as usize;
            for j in 0..parts {
                let t = (j as f32 + 0.5) / parts as f32;
                let wide = rng.range(0.32, 0.72) * (1.0 - 0.5 * t);
                Patch { thick: 0.85, ..patch(at(t), Vec3::new(rng.range(-0.4, 0.4), 0.25, 1.0), Vec3::new(wide, long / parts as f32 * 1.1, 0.14), 1.0) }.fill(&mut m, Sprig::Ivy, seed + (k * 16 + j) as u64, lod);
            }
        }
        m
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn town_plants_grow_lighter_with_distance() {
        let all = [
            ("box flowers", box_flowers(1), 30_000),
            ("geranium", geranium(2), 30_000),
            ("herb", herb(3), 12_000),
            ("trailing", trailing(4), 30_000),
            // a whole wall of it, seen so only from 8 m
            ("bougainvillea", bougain_drape(5), 250_000),
            ("pergola", pergola_canopy(6), 40_000),
            ("vine", vine_canopy(7), 30_000),
            ("lemon", lemon_tree(8), 40_000),
            ("agave", agave(9), 3_000),
            ("succulent", succulent(10), 3_000),
            ("ivy leaf", ivy_leaf(true), 40),
            ("cliff vines", cliff_vines(11, Vec2::new(4.0, 8.0)), 120_000),
        ];
        for (name, steps, most) in &all {
            let tris: Vec<usize> = steps.iter().map(|s| s.1.triangle_count()).collect();
            eprintln!("{name:14} {tris:?}");
            assert!(tris[0] <= *most, "{name}: {tris:?}");
            // a few hundred triangles need not get fewer
            assert!(tris.windows(2).all(|w| w[1] * 4 < w[0] * 3 || w[0] < 300), "{name}: {tris:?}");
            for (_, m) in steps {
                assert!(m.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|f| f.is_finite())), "{name}");
            }
        }
    }
}
