// SPDX-License-Identifier: MPL-2.0
//! Our finished people, one shape for each picture of their step: for streets with passers-by.

use std::collections::HashMap;

use bevy_math::Vec3;
use foreplay_people::loose::{LooseGarment, Piece};
use foreplay_people::{Motion, MotionLibrary, Mover, Person, Style};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::people_bridge::{people_face, people_hair};
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};

use crate::render::Res;

/// Somebody of the cast and what they wear. Colours are 0xrrggbb.
pub struct Who {
    pub name: &'static str,
    pub top: u32,
    pub bottom: u32,
    pub hair: u32,
    /// Degrees that somebody standing lifts the chin, negative is up.
    pub chin: f32,
    /// Shirt, trousers and shoes hang loose and swing along, instead of lying close.
    pub loose: bool,
}

pub struct Passer {
    /// Body and hair for every picture. A vertex's `aux` says what it is: 0 skin, 1 hair cap,
    /// 2 top, 3 trousers, 4 shoes, 5 white and 6 middle of the eyes; for hair it is 0..1 by strand.
    pub shapes: Vec<[ScatterPrototype; 2]>,
    /// How far one loop carries them (m). Standing people: 0.
    pub stride: f32,
    /// Pictures of a loop at 24 a second.
    pub frames: f32,
    /// Skin, hair, top, trousers, shoes.
    pub colours: [[f32; 3]; 5],
}

/// 0..1, always the same for a seed.
pub fn own(i: u32) -> f32 {
    let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}

fn vert(p: Vec3, n: Vec3, uv: [f32; 2], aux: f32) -> ScatterVertex {
    ScatterVertex { pos: p.to_array(), normal: n.to_array(), uv, aux }
}

/// A coarser shape: one vertex for each cell of the size that `cell` gives (m).
pub fn thin(vs: &[(Vec3, Vec3, f32)], tris: &[[u32; 3]], cell: impl Fn(Vec3) -> f32) -> (Vec<ScatterVertex>, Vec<u32>) {
    let mut map: HashMap<(i32, i32, i32, i32), u32> = HashMap::new();
    let mut sum: Vec<(Vec3, Vec3, f32, f32)> = Vec::new();
    let to: Vec<u32> = vs
        .iter()
        .map(|&(p, n, a)| {
            let c = cell(p);
            // opposite faces of thin parts stay apart
            let side = i32::from(n.x > 0.0) + 2 * i32::from(n.z > 0.0) + 4 * (a as i32);
            let q = (p / c).floor();
            let key = (q.x as i32 * 4 + (c * 1000.0) as i32 * 100_000, q.y as i32, q.z as i32, side);
            let id = *map.entry(key).or_insert_with(|| {
                sum.push((Vec3::ZERO, Vec3::ZERO, 0.0, a));
                sum.len() as u32 - 1
            });
            let s = &mut sum[id as usize];
            s.0 += p;
            s.1 += n;
            s.2 += 1.0;
            id
        })
        .collect();
    let out = sum.iter().map(|s| vert(s.0 / s.2, s.1.normalize_or(Vec3::Y), [0.0; 2], s.3)).collect();
    let ix = tris.iter().map(|t| t.map(|i| to[i as usize])).filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).flatten().collect();
    (out, ix)
}

/// Cloth hangs off the body and folds.
fn dressed(p: Vec3, n: Vec3, kind: f32, seed: f32) -> Vec3 {
    let fold = (p.y * 46.0 + p.x * 30.0 + 2.0 * (p.z * 25.0 + seed).sin()).sin() * 0.5 + 0.5;
    match kind as i32 {
        2 => p + n * (0.013 + 0.006 * fold),
        3 => p + n * (0.013 + 0.007 * fold),
        4 => p + n * 0.006,
        1 => p + n * 0.004,
        _ => p,
    }
}

/// Points and normals of a garment.
type Cloth = (Vec<Vec3>, Vec<Vec3>);

fn cloth(g: &mut LooseGarment, skin: &[[f32; 3]], dt: f32) -> Cloth {
    g.step(skin, dt);
    g.mesh()
}

/// `index` varies the gait and the cut of the clothes. `poses` leaves out pictures.
pub fn passer(w: &Who, index: usize, walks: bool, poses: Option<usize>, materials: [u32; 2]) -> Res<Passer> {
    let lin = |c: u32| [16, 8, 0].map(|k| (((c >> k) & 255) as f32 / 255.0).powf(2.2));
    let mut p: Person = cast_person(cast_member(w.name).ok_or("no such person")?)?;
    p.outfit.top = lin(w.top);
    p.outfit.bottom = lin(w.bottom);
    p.outfit.hair_color = lin(w.hair);
    p.outfit.legs = foreplay_people::Legs::Long;
    p.outfit.sleeves = if index % 2 == 0 { foreplay_people::Sleeves::Long } else { foreplay_people::Sleeves::Short };
    let fit = p.outfit;
    p.set_outfit(fit);
    let colours = [p.skin_albedo(), fit.hair_color, fit.top, fit.bottom, [0.75, 0.75, 0.8]];
    // walkers: one loop of steady steps, with the feet held to the ground by the motion library
    let (mut steps, mut stride, mut frames) = (Vec::new(), 0.0, 96.0);
    if walks {
        let beat = 25 + index % 3;
        let pace = 1.32 + 0.05 * index as f32;
        let library = MotionLibrary::own(&Style { walk_speed: pace, stride_s: beat as f32 / 24.0, ..if index % 2 == 0 { Style::confident() } else { Style::default() } });
        let v = pace * p.height_m / 1.75;
        let mut m = Mover::new(&library, &p, [0.0; 3], 0.0).ok_or("no legs to walk on")?;
        for k in 1..=96 {
            m.follow([0.0, 0.0, v * k as f32 / 24.0], 0.0, [0.0, 0.0, v], 1.0 / 24.0);
        }
        for k in 97..=97 + 170 {
            m.follow([0.0, 0.0, v * k as f32 / 24.0], 0.0, [0.0, 0.0, v], 1.0 / 24.0);
            let mut skin = p.pose(&m.pose(0.0))?;
            skin.iter_mut().for_each(|q| q[2] -= v * k as f32 / 24.0);
            steps.push(skin);
        }
        let miss = |a: usize, n: usize| steps[a].iter().zip(&steps[a + n]).step_by(23).map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b))).sum::<f32>() * 23.0 / steps[0].len() as f32;
        let (from, best) = (0..130usize).flat_map(|a| (20..=34usize).map(move |n| (a, n))).min_by(|a, b| miss(a.0, a.1).total_cmp(&miss(b.0, b.1))).unwrap_or((0, beat));
        println!("{}: loop of {best} pictures, {:.1} mm off where it closes", w.name, miss(from, best) * 1e3);
        // what is left over is spread over the loop
        let (head, tail) = (steps[from].clone(), steps[from + best].clone());
        steps.drain(..from);
        steps.truncate(best);
        for (k, skin) in steps.iter_mut().enumerate() {
            let f = k as f32 / best as f32;
            for ((q, a), b) in skin.iter_mut().zip(&head).zip(&tail) {
                (0..3).for_each(|c| q[c] += (a[c] - b[c]) * f);
            }
        }
        (stride, frames) = (v * best as f32 / 24.0, best as f32);
    }
    let poses = poses.unwrap_or(if walks { steps.len() } else { 12 });
    let mut shapes = Vec::new();
    let mut garments = if w.loose { LooseGarment::outfit(&p) } else { Vec::new() };
    // twice round the loop, so that the cloth swings the same at its end as at its start
    let mut worn: Vec<Vec<Cloth>> = Vec::new();
    for skin in steps.iter().chain(&steps) {
        worn.push(garments.iter_mut().map(|g| cloth(g, skin, 1.0 / 24.0)).collect());
    }
    worn.drain(..steps.len());
    // what the clothes cover is not drawn
    let mut under = vec![false; p.rest_skin().len()];
    garments.iter().flat_map(LooseGarment::covers).for_each(|i| under[i as usize] = true);
    for k in 0..poses {
        let skin = if walks {
            steps[k * steps.len() / poses].clone()
        } else {
            let mut pose = Motion::Idle.pose(&p.anatomy, Motion::Idle.period() * k as f32 / poses as f32);
            pose.rotate("cervical_5", [1.0, 0.0, 0.0], w.chin);
            let mut skin = p.pose(&pose)?;
            let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
            skin.iter_mut().for_each(|v| v[1] -= low);
            skin
        };
        let mesh = p.mesh(&skin);
        // one number per triangle for what covers it: colours of the mesh name it
        let code = |c: [f32; 3]| -> f32 {
            let near = |q: [f32; 3]| (0..3).map(|k| (c[k] - q[k]).abs()).sum::<f32>();
            [(0.0, p.skin_albedo()), (1.0, fit.hair_color), (2.0, fit.top), (3.0, fit.bottom), (4.0, fit.shoes)].into_iter().min_by(|a, b| near(a.1).total_cmp(&near(b.1))).map_or(0.0, |x| x.0)
        };
        let of: Vec<f32> = mesh.colors.iter().map(|&c| code(c)).collect();
        let mut map: HashMap<(u32, u32), u32> = HashMap::new();
        let mut vs: Vec<(Vec3, Vec3, f32)> = Vec::new();
        let tris: Vec<[u32; 3]> = mesh
            .indices
            .chunks_exact(3)
            .filter(|t| !t.iter().all(|&i| under.get(i as usize).is_some_and(|u| *u)))
            .map(|t| {
                let cover = [0, 1, 2].map(|k| of[t[k] as usize]).into_iter().fold(0.0f32, f32::max);
                [t[0], t[1], t[2]].map(|i| {
                    *map.entry((i, cover as u32)).or_insert_with(|| {
                        let (q, n) = (Vec3::from(mesh.positions[i as usize]), Vec3::from(mesh.normals[i as usize]));
                        vs.push((if w.loose { q } else { dressed(q, n, cover, index as f32) }, n, cover));
                        vs.len() as u32 - 1
                    })
                })
            })
            .collect();
        let mut tris = tris;
        let now: Vec<Cloth> = if walks { worn[k * steps.len() / poses].clone() } else { garments.iter_mut().map(|g| cloth(g, &skin, 0.0)).collect() };
        for (g, (at, normals)) in garments.iter().zip(now) {
            let first = vs.len() as u32;
            let cover = match g.piece {
                Piece::Shirt => 2.0,
                Piece::Trousers => 3.0,
                Piece::Shoes => 4.0,
            };
            vs.extend(at.into_iter().zip(normals).map(|(q, n)| (q, n, cover)));
            tris.extend(g.triangles.iter().map(|t| t.map(|i| i + first)));
        }
        // hems need finer cells than close clothes
        let mut fine = thin(&vs, &tris, |p| if p.y > 1.38 { 0.0085 } else if w.loose { 0.0095 } else { 0.0145 });
        let coarse = thin(&vs, &tris, |_| 0.045);
        if let Ok(face) = people_face(&p, &skin, [0.0, 2.0, 5.0]) {
            for e in &face.eyes {
                let n = fine.0.len() as u32;
                fine.0.extend(e.positions.iter().map(|&q| {
                    let d = (q - e.centre).normalize_or(Vec3::Z);
                    vert(q, d, [0.0; 2], if d.z > 0.86 { 6.0 } else { 5.0 })
                }));
                fine.1.extend(e.indices.iter().map(|&i| i as u32 + n));
            }
        }
        let body = ScatterPrototype {
            lods: vec![ScatterLod { vertices: fine.0, indices: fine.1, min_px: 60.0 }, ScatterLod { vertices: coarse.0, indices: coarse.1, min_px: 0.0 }],
            material: materials[0],
            two_sided: true,
        };
        // hair as narrow ribbons
        let ribbons = |count: usize, wide: f32| {
            let (mut vs, mut ix) = (Vec::new(), Vec::new());
            for (j, g) in people_hair(&p, &skin, count).iter().enumerate() {
                let pts = &g.strand.points;
                if pts.len() < 2 {
                    continue;
                }
                let root = pts[0];
                let head = Vec3::new(0.0, root.y - 0.05, root.z * 0.5);
                let n = vs.len() as u32;
                let m = 4.min(pts.len());
                for k in 0..m {
                    let q = pts[k * (pts.len() - 1) / (m - 1)];
                    let k2 = (k + 1).min(m - 1) * (pts.len() - 1) / (m - 1);
                    let k0 = k.saturating_sub(1) * (pts.len() - 1) / (m - 1);
                    let along = (pts[k2] - pts[k0]).normalize_or(-Vec3::Y);
                    let outward = (q - head).normalize_or(Vec3::Y);
                    let side = along.cross(outward).normalize_or(Vec3::X) * wide * if k + 1 == m { 0.3 } else { 1.0 };
                    for e in [-1.0f32, 1.0] {
                        vs.push(vert(q + side * e, (outward + side.normalize_or(Vec3::X) * e * 0.5).normalize(), [k as f32 / m as f32, 0.0], own(j as u32)));
                    }
                    if k > 0 {
                        let b = n + 2 * k as u32;
                        ix.extend([b - 2, b - 1, b, b, b - 1, b + 1]);
                    }
                }
            }
            (vs, ix)
        };
        let (mut a, mut b) = (ribbons(1300, 0.0034), ribbons(200, 0.010));
        for l in [&mut a, &mut b] {
            if l.1.is_empty() {
                l.0 = vec![ScatterVertex::default(); 3];
                l.1 = vec![0, 1, 2];
            }
        }
        let hair = ScatterPrototype {
            lods: vec![ScatterLod { vertices: a.0, indices: a.1, min_px: 16.0 }, ScatterLod { vertices: b.0, indices: b.1, min_px: 0.0 }],
            material: materials[1],
            two_sided: true,
        };
        shapes.push([body, hair]);
    }
    Ok(Passer { shapes, stride, frames, colours })
}
