// SPDX-License-Identifier: MPL-2.0
//! Statues of the Palace of Fine Arts (`foreplay-polyamour::fair_palace_figures`): the women who
//! lean on the boxes of the colonnades, the men in the niches of the attic, the women on the
//! capitals and under the dome.
//!
//! Licensed under `MPL-2.0`.
//!
//! Bodies are people of `foreplay-people` in a pose; cloth is laid over them here: a sheet is hung
//! from the widest places of the body, gathered into folds and, where the statue does so, tied
//! below the feet. The poses follow the photographs ("Ellerhusen maidens 1915", "Palace of Fine
//! Arts 24", "Palace 27" on Wikimedia Commons). They are our own figures in the pose of the
//! statues, not copies of the faces and bodies by Ulric Ellerhusen and his fellows.

use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::building_trim::join;
use crate::classical::*;
use crate::classical_column::ball;
use crate::fair_palace_ornament::{tongue, turned_by};
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_people::Side::{Left, Right};
use foreplay_people::motion::curl_hand;
use foreplay_people::{Person, PersonRecipe, PoseSpec};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// How a figure is dressed. Heights are shares of her standing height.
#[derive(Clone, Copy, Debug)]
struct Dress {
    /// Upper edge of the cloth in front and at the back.
    top: [f64; 2],
    hem: f64,
    folds: f64,
    /// Tie the cloth below the feet.
    tied: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hair {
    /// Plaits wound to a knot on the crown.
    Knot,
    /// Short curls.
    Curls,
}

fn normals(m: &mut PieceMesh) {
    // points that lie together share their normal, so no seam shows
    let key = |p: [f32; 3]| p.map(|v| (v * 20000.0).round() as i32);
    let mut sum: HashMap<[i32; 3], DVec3> = HashMap::new();
    let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    for t in m.indices.chunks_exact(3) {
        let f = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        for &i in t {
            *sum.entry(key(m.vertices[i as usize].pos))
                .or_insert(DVec3::ZERO) += f;
        }
    }
    for v in &mut m.vertices {
        v.normal = sum
            .get(&key(v.pos))
            .copied()
            .unwrap_or(DVec3::Y)
            .normalize_or(DVec3::Y)
            .as_vec3()
            .to_array();
    }
}

/// Coarser copy: points in one cell of a grid become one.
fn coarse(m: &PieceMesh, cell: f64) -> PieceMesh {
    let mut id: HashMap<[i32; 3], (u32, DVec3, DVec3, f64)> = HashMap::new();
    let mut to = Vec::with_capacity(m.vertices.len());
    for v in &m.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        let k = (p / cell).floor().as_ivec3().to_array();
        let n = id.len() as u32;
        let e = id.entry(k).or_insert((n, DVec3::ZERO, DVec3::ZERO, 0.0));
        e.1 += p;
        e.2 += DVec3::from(v.normal.map(f64::from));
        e.3 += 1.0;
        to.push(e.0);
    }
    let mut out = PieceMesh {
        vertices: vec![
            PieceVertex {
                pos: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0; 2],
                edge: 0.0
            };
            id.len()
        ],
        indices: vec![],
    };
    for (i, p, n, k) in id.into_values() {
        let v = &mut out.vertices[i as usize];
        v.pos = (p / k).as_vec3().to_array();
        v.normal = n.normalize_or(DVec3::Y).as_vec3().to_array();
    }
    for t in m.indices.chunks_exact(3) {
        let q = [to[t[0] as usize], to[t[1] as usize], to[t[2] as usize]];
        if q[0] != q[1] && q[1] != q[2] && q[0] != q[2] {
            out.indices.extend(q);
        }
    }
    out
}

/// Levels of detail of a figure about `h` high.
pub fn figure_lods(m: PieceMesh, h: f64) -> Vec<PieceLod> {
    let (a, b, c) = (
        coarse(&m, h / 130.0),
        coarse(&m, h / 55.0),
        coarse(&m, h / 20.0),
    );
    vec![
        PieceLod {
            mesh: m,
            min_px: 420.0,
        },
        PieceLod {
            mesh: a,
            min_px: 130.0,
        },
        PieceLod {
            mesh: b,
            min_px: 40.0,
        },
        PieceLod {
            mesh: c,
            min_px: 0.0,
        },
    ]
}

fn wave(x: f64, seed: f64) -> f64 {
    let h = |i: f64| ((i * 127.1 + seed * 311.7).sin() * 43758.5453).rem_euclid(1.0);
    let i = x.floor();
    let t = x - i;
    let s = t * t * (3.0 - 2.0 * t);
    h(i) * (1.0 - s) + h(i + 1.0) * s
}

/// A person in a pose, standing height 1, soles near Y = 0, facing +Z, with her cloth and hair.
fn figure(
    recipe: &PersonRecipe,
    pose: &PoseSpec,
    hair: Hair,
    dress: Option<Dress>,
) -> Result<PieceMesh, String> {
    let person = Person::new(recipe).map_err(|e| format!("{e:?}"))?;
    let rest = person.rest_skin();
    let posed = person.pose(pose).map_err(|e| format!("{e:?}"))?;
    let mesh = person.mesh(&posed);
    let p3 = |v: [f32; 3]| DVec3::from(v.map(f64::from));
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in &rest {
        lo = lo.min(p3(*v));
        hi = hi.max(p3(*v));
    }
    let tall = hi.y - lo.y;
    let at = |v: [f32; 3]| (p3(v) - DVec3::Y * lo.y) / tall;
    let mut out = PieceMesh::default();
    for i in 0..mesh.positions.len() {
        out.vertices.push(PieceVertex {
            pos: at(mesh.positions[i]).as_vec3().to_array(),
            normal: mesh.normals[i],
            uv: mesh.uvs[i],
            edge: 0.0,
        });
    }
    let r = |i: usize| at(rest[i]);
    // legs and feet are under the cloth
    let arm = |q: DVec3| q.x.abs() > 0.115 && q.y > 0.6;
    let shown = |i: u32| {
        let q = r(mesh.source[i as usize] as usize);
        arm(q) || dress.is_none_or(|d| q.y > d.top[0].min(d.top[1]) - 0.05)
    };
    out.indices = mesh
        .indices
        .chunks_exact(3)
        .filter(|t| t.iter().any(|&i| shown(i)))
        .flatten()
        .copied()
        .collect();

    // hair over the crown, by moving the skin of the skull; the knot sits high on the back of it
    let (mut head, mut knot) = ((DVec3::ZERO, 0.0f64), (DVec3::ZERO, 0.0f64));
    let (mut z0, mut z1) = (f64::MAX, f64::MIN);
    for i in 0..posed.len() {
        let q = r(i);
        if q.y > 0.935 && q.y < 0.955 && q.x.abs() < 0.06 {
            z0 = z0.min(q.z);
            z1 = z1.max(q.z);
        }
    }
    let depth = |z: f64| (z - z0) / (z1 - z0);
    for (i, v) in posed.iter().enumerate() {
        let q = r(i);
        if q.x.abs() < 0.06 && q.y > 0.90 {
            head = (head.0 + at(*v), head.1 + 1.0);
        }
        if q.x.abs() < 0.012 && q.y > 0.945 && (0.0..0.30).contains(&depth(q.z)) {
            knot = (knot.0 + at(*v), knot.1 + 1.0);
        }
    }
    let head = head.0 / head.1.max(1.0);
    let knot = if knot.1 > 0.0 {
        knot.0 / knot.1
    } else {
        head + DVec3::Y * 0.05
    };
    for (i, v) in out.vertices.iter_mut().enumerate() {
        let q = r(mesh.source[i] as usize);
        if q.x.abs() < 0.08 && q.y > 0.87 {
            let ss = |a: f64, b: f64, x: f64| {
                let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let front = ss(0.45, 0.72, depth(q.z));
            let full = front * ss(0.950, 0.966, q.y) + (1.0 - front) * ss(0.890, 0.915, q.y);
            let a = q.x.atan2(q.z - (z0 + z1) * 0.5);
            let lock = match hair {
                // plaits laid round the head, one above the other
                Hair::Knot => {
                    0.0120
                        * ((q.y * 330.0).sin().abs()
                            * (0.65
                                + 0.35 * (a * 16.0 + (q.y * 330.0 / PI).floor() * 1.7).sin().abs()))
                }
                Hair::Curls => {
                    0.0130
                        * ((a * 10.0 + 1.5 * (q.y * 190.0).sin()).sin()
                            * (q.y * 330.0 + 1.3 * (a * 7.0).cos()).sin())
                        .abs()
                }
            };
            let p = DVec3::from(v.pos.map(f64::from))
                + DVec3::from(v.normal.map(f64::from)) * full * (0.007 + lock);
            v.pos = p.as_vec3().to_array();
        }
    }
    normals(&mut out);
    if hair == Hair::Knot {
        // two plaits wound to a knot, est. 5 % of her height across
        let up = (knot - head).normalize_or(DVec3::Y);
        let x = up.cross(DVec3::Z).normalize_or(DVec3::X);
        let t = DMat3::from_cols(x, up, x.cross(up));
        for (k, (r, y)) in [(0.029, 0.004), (0.021, 0.016), (0.011, 0.026)]
            .into_iter()
            .enumerate()
        {
            let n = 15 - 4 * k;
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                let b = ball(DVec3::ZERO, v3(0.0095, 0.0080, 0.0068), 6);
                let q = DMat3::from_rotation_y(a) * DMat3::from_rotation_z(0.6);
                join(
                    &mut out,
                    &turned_by(b, t * q, knot + t * v3(a.sin() * r, y, a.cos() * r)),
                );
            }
        }
        join(
            &mut out,
            &turned_by(
                ball(DVec3::ZERO, v3(0.026, 0.022, 0.026), 9),
                t,
                knot + up * 0.006,
            ),
        );
    }
    let Some(d) = dress else {
        return Ok(out);
    };

    // ---- the cloth ----
    let (na, nr) = (220usize, 150usize);
    let top = d.top[0].max(d.top[1]);
    let dy = (top - d.hem) / (nr - 1) as f64;
    let under: Vec<DVec3> = (0..posed.len())
        .filter(|&i| !arm(r(i)))
        .map(|i| at(posed[i]))
        .filter(|p| p.y > d.hem - 0.01 && p.y < top + 0.01)
        .collect();
    // middle of the body at every height
    let mut mid = vec![(DVec2::MAX, DVec2::MIN); nr];
    for p in &under {
        let k = (((p.y - d.hem) / dy).round().max(0.0) as usize).min(nr - 1);
        for m in &mut mid[k.saturating_sub(2)..(k + 3).min(nr)] {
            m.0 = m.0.min(v2(p.x, p.z));
            m.1 = m.1.max(v2(p.x, p.z));
        }
    }
    let mut c: Vec<DVec2> = mid
        .iter()
        .map(|m| {
            if m.0.x < 9.0 {
                (m.0 + m.1) * 0.5
            } else {
                DVec2::NAN
            }
        })
        .collect();
    let first = c
        .iter()
        .find(|c| c.is_finite())
        .copied()
        .unwrap_or(DVec2::ZERO);
    let mut last = first;
    for q in &mut c {
        if q.is_finite() { last = *q } else { *q = last }
    }
    for _ in 0..12 {
        let p = c.clone();
        for i in 1..nr - 1 {
            c[i] = (p[i - 1] + p[i] * 2.0 + p[i + 1]) * 0.25;
        }
    }
    let mut env = vec![vec![0.0f64; na]; nr];
    for p in &under {
        let k = (((p.y - d.hem) / dy).round().max(0.0) as usize).min(nr - 1);
        for row in k.saturating_sub(1)..=(k + 1).min(nr - 1) {
            let q = v2(p.x, p.z) - c[row];
            let a = ((q.x.atan2(q.y).rem_euclid(TAU) / TAU) * na as f64) as usize % na;
            for da in [na - 1, 0, 1] {
                let e = &mut env[row][(a + da) % na];
                *e = e.max(q.length());
            }
        }
    }
    for row in &mut env {
        for _ in 0..30 {
            let p = row.clone();
            for i in 0..na {
                if row[i] == 0.0 {
                    row[i] = p[(i + na - 1) % na].max(p[(i + 1) % na]) * 0.99;
                }
            }
        }
    }
    let mut rad = env.clone();
    for i in (0..nr - 1).rev() {
        for a in 0..na {
            // the cloth clings: it falls in a little below what holds it
            rad[i][a] = (env[i][a] + 0.006).max(rad[i + 1][a] - 0.16 * dy);
        }
    }
    for row in &mut rad {
        for _ in 0..7 {
            let p = row.clone();
            for i in 0..na {
                row[i] = (p[(i + na - 1) % na] + 2.0 * p[i] + p[(i + 1) % na]) * 0.25;
            }
        }
    }
    // and along its fall, so that knees and feet show as soft swellings
    for _ in 0..10 {
        let p = rad.clone();
        for i in 1..nr - 1 {
            for a in 0..na {
                rad[i][a] = (p[i - 1][a] + 2.0 * p[i][a] + p[i + 1][a]) * 0.25;
            }
        }
    }
    let rows: Vec<Vec<DVec3>> = (0..nr)
        .map(|i| {
            (0..na)
                .map(|a| {
                    let ang = (a as f64 + 0.5) / na as f64 * TAU;
                    let back = (1.0 - ang.cos()) * 0.5;
                    let edge = d.top[0] + (d.top[1] - d.top[0]) * back;
                    let s = i as f64 / (nr - 1) as f64;
                    let y = d.hem + (edge - d.hem) * s;
                    let row = (((y - d.hem) / dy).round() as usize).min(nr - 1);
                    let t = 1.0 - s;
                    // long folds that start at the hips, wander and join
                    let mut f = 0.0;
                    for (k, w, sd) in [(8.0, 1.0, 1.0), (13.0, 0.6, 2.0), (21.0, 0.3, 3.0)] {
                        let ph = 2.6 * wave(y * 3.0, sd) + 1.7 * wave(ang * 1.3, sd + 4.0);
                        f += w * (ang * k * 0.5 + ph).sin().abs().powf(0.75);
                    }
                    let mut out = 0.013 * d.folds * (t * 1.6).min(1.0).powf(0.7) * (f / 1.9 - 0.35);
                    // hanging swags across the seat and the front, deepest in the middle
                    let x = if ang.cos() < 0.0 {
                        ang - PI
                    } else if ang > PI {
                        ang - TAU
                    } else {
                        ang
                    };
                    let u = (y - d.hem) / (edge - d.hem);
                    let sw = (y * 21.0 - 0.9 * x * x + 1.3 * wave(x * 1.5, 9.0) + 0.6 * x)
                        .rem_euclid(1.0);
                    out += 0.0045
                        * d.folds
                        * (1.0 - x.abs() / 1.6).clamp(0.0, 1.0).sqrt()
                        * (-((u - 0.66) / 0.24).powi(2)).exp()
                        * (sw.powf(0.6) * (1.0 - sw).powf(0.35) * 2.0 - 0.5);
                    // rolled edge at the top
                    let roll = (edge - y) / 0.030;
                    if roll < 1.0 {
                        out += 0.011 * (1.0 - (2.0 * roll - 1.0).powi(2)).max(0.0).sqrt()
                            + 0.0010 * (ang * 9.0 + y * 90.0).sin();
                    }
                    let mut q = rad[row][a] + out;
                    if i == nr - 1 {
                        q = env[row][a] - 0.02;
                    }
                    if d.tied {
                        // gathered to a knot below the feet, est. at a tenth of her height
                        let g = (1.0 - (y - d.hem) / 0.17).clamp(0.0, 1.0);
                        let g = g * g * (3.0 - 2.0 * g);
                        let pleat = 1.0 + 0.16 * g * (ang * 11.0).sin();
                        q = (q * (1.0 - g) + 0.032 * g) * pleat;
                    } else {
                        q *= 1.0 + 0.10 * (1.0 - (y - d.hem) / 0.05).clamp(0.0, 1.0).powi(2);
                    }
                    v3(c[row].x + ang.sin() * q, y, c[row].y + ang.cos() * q)
                })
                .collect()
        })
        .collect();
    let mut robe = skin(&rows, true);
    join(&mut robe, &fan_lid(&rows[0], -DVec3::Y));
    join(&mut out, &robe);
    if d.tied {
        // the end of the cloth spreads out below the knot
        let o = v3(c[0].x, d.hem, c[0].y);
        join(
            &mut out,
            &ball(o + DVec3::Y * 0.008, v3(0.040, 0.016, 0.036), 9),
        );
        let rows: Vec<Vec<DVec3>> = (0..=12)
            .map(|i| {
                let t = f64::from(i) / 12.0;
                (0..96)
                    .map(|a| {
                        let g = TAU * f64::from(a) / 96.0;
                        let r = (0.026 + 0.042 * t.powf(1.3))
                            * (1.0 + (0.10 + 0.16 * t) * (g * 11.0).sin());
                        o + v3(
                            g.sin() * r * 1.25,
                            -0.115 * t * (1.0 + 0.10 * (g * 11.0).sin()),
                            g.cos() * r * 0.8,
                        )
                    })
                    .collect()
            })
            .rev()
            .collect();
        join(&mut out, &skin(&rows, true));
    }
    Ok(out)
}

/// A strip of cloth that hangs from `a` down to `b` on a face that looks along `n`, its edge laid
/// in zigzag folds.
fn cascade(a: DVec3, b: DVec3, n: DVec3, w: f64) -> PieceMesh {
    let along = (b - a).normalize_or(-DVec3::Y);
    let side = n.cross(along).normalize_or(DVec3::X);
    let steps = 90;
    let rows: Vec<Vec<DVec3>> = (0..=steps)
        .map(|i| {
            let t = f64::from(i) / f64::from(steps);
            // seven folds that open like shells
            let k = t * 7.0;
            let s = k.fract();
            let open = 0.45 + 0.55 * (PI * s.powf(0.7)).sin();
            let half = w * 0.5 * open * (1.0 - 0.35 * (2.0 * t - 1.0).powi(2));
            let deep = w * (0.10 + 0.16 * (1.0 - s));
            let p = a.lerp(b, t);
            let mut ring: Vec<DVec3> = (0..=12)
                .map(|j| {
                    let u = -1.0 + 2.0 * f64::from(j) / 12.0;
                    p + side * u * half
                        + n * deep * (0.55 + 0.45 * (u * 8.0 + s * 2.0).cos()) * (1.0 - 0.5 * u * u)
                })
                .collect();
            ring.push(p + side * half * 0.95 - n * 0.02);
            ring.push(p - side * half * 0.95 - n * 0.02);
            ring
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -along));
    join(&mut m, &lid(&rows[90], along));
    outward(m)
}

/// The woman who weeps into the box: seen from behind, arms spread along its rim, head sunk
/// between them, bare to the hips. She faces +Z, into the corner; its two faces run back from her
/// at 45 degrees. Height 1 from the sole to the crown when upright; the rim is at [`RIM`].
pub fn maiden() -> Result<PieceMesh, String> {
    let mut p = PoseSpec::rest();
    for s in [Left, Right] {
        // upper arms lie along the rim, forearms hang over it into the box
        p.rotate_side("humerus", s, Y, -40.0);
        p.rotate_side("humerus", s, Z, -11.0);
        for b in ["ulna", "radius"] {
            p.rotate_side(b, s, Y, -62.0);
        }
        curl_hand(&mut p, s, 0.35);
        p.rotate_side("femur", s, Z, -2.0);
    }
    // one knee eased forward
    p.rotate_side("femur", Left, X, -12.0);
    p.rotate_side("tibia", Left, X, 22.0);
    p.rotate("lumbar_1", X, 4.0);
    p.rotate("thoracic_4", X, 9.0);
    p.rotate("cervical_5", X, 18.0);
    p.rotate("skull", X, 14.0);
    let r = PersonRecipe {
        body_fat: 0.24,
        muscle: 1.15,
        ..PersonRecipe::woman(12, 1.70, 64.0)
    };
    let mut m = figure(
        &r,
        &p,
        Hair::Knot,
        Some(Dress {
            top: [0.60, 0.575],
            hem: 0.115,
            folds: 1.7,
            tied: true,
        }),
    )?;
    // the ends of her cloth fall down both faces beside her
    for s in [-1.0, 1.0] {
        let f = std::f64::consts::FRAC_1_SQRT_2;
        let (n, along) = (v3(s * f, 0.0, -f), v3(s * f, 0.0, f));
        let e = |t: f64, y: f64| v3(0.0, y, FACE) + along * t + n * 0.012;
        join(&mut m, &cascade(e(0.158, 0.61), e(0.112, 0.06), n, 0.060));
    }
    Ok(m)
}
/// Height of the rim under the maidens' arms, and how far in front of their middle the corner of
/// the box stands, in shares of the figure.
pub const RIM: f64 = 0.735;
pub const FACE: f64 = 0.045;

/// The man in the niche of the attic: his arms lifted, both hands at his chin, a cloth over his
/// back and round his hips. Faces +Z, height 1.
pub fn niche_man() -> Result<PieceMesh, String> {
    let mut p = PoseSpec::rest();
    for s in [Left, Right] {
        p.rotate_side("humerus", s, Y, -46.0);
        p.rotate_side("humerus", s, Z, if s == Left { -34.0 } else { -14.0 });
        for b in ["ulna", "radius"] {
            p.rotate_side(b, s, Y, -118.0);
        }
        curl_hand(&mut p, s, 0.75);
    }
    p.rotate("lumbar_1", Y, 4.0);
    p.rotate("skull", Y, 22.0);
    p.rotate("skull", X, -5.0);
    p.rotate_side("femur", Right, X, -8.0);
    p.rotate_side("tibia", Right, X, 14.0);
    let r = PersonRecipe {
        body_fat: 0.11,
        muscle: 1.7,
        ..PersonRecipe::man(31, 1.85, 92.0)
    };
    let mut m = figure(
        &r,
        &p,
        Hair::Curls,
        Some(Dress {
            top: [0.555, 0.585],
            hem: 0.01,
            folds: 1.3,
            tied: false,
        }),
    )?;
    // the cloth behind him hangs from both forearms to the ground
    for s in [-1.0, 1.0] {
        join(
            &mut m,
            &cascade(
                v3(s * 0.21, 0.80, -0.02),
                v3(s * 0.19, 0.03, -0.03),
                DVec3::Z,
                0.12,
            ),
        );
        join(
            &mut m,
            &cascade(
                v3(s * 0.145, 0.78, -0.07),
                v3(s * 0.15, 0.03, -0.06),
                DVec3::Z,
                0.13,
            ),
        );
    }
    Ok(m)
}

/// The woman in the middle of each side of the rotunda's capitals: bare arms spread down to the
/// leaves, a girdle at the hips. Faces +Z, height 1.
pub fn capital_woman() -> Result<PieceMesh, String> {
    let mut p = PoseSpec::rest();
    for s in [Left, Right] {
        p.rotate_side("humerus", s, Z, -52.0);
        p.rotate_side("humerus", s, Y, 6.0);
        curl_hand(&mut p, s, 0.4);
    }
    p.rotate("skull", X, 6.0);
    let r = PersonRecipe {
        body_fat: 0.25,
        ..PersonRecipe::woman(7, 1.70, 63.0)
    };
    figure(
        &r,
        &p,
        Hair::Knot,
        Some(Dress {
            top: [0.80, 0.80],
            hem: 0.02,
            folds: 0.8,
            tied: false,
        }),
    )
}

/// The winged woman on the inner columns with a horn of plenty at each side ("Priestess of
/// Culture", Herbert Adams). Faces +Z, height 1 without the tips of her wings.
pub fn priestess() -> Result<PieceMesh, String> {
    let mut p = PoseSpec::rest();
    for s in [Left, Right] {
        p.rotate_side("humerus", s, Z, -70.0);
        p.rotate_side("humerus", s, Y, 8.0);
        for b in ["ulna", "radius"] {
            p.rotate_side(b, s, Y, -46.0);
        }
        curl_hand(&mut p, s, 0.6);
    }
    p.rotate("skull", X, 8.0);
    let r = PersonRecipe {
        body_fat: 0.24,
        ..PersonRecipe::woman(19, 1.72, 63.0)
    };
    let mut m = figure(
        &r,
        &p,
        Hair::Knot,
        Some(Dress {
            top: [0.815, 0.815],
            hem: 0.0,
            folds: 1.5,
            tied: false,
        }),
    )?;
    for s in [-1.0, 1.0] {
        // horn: narrow end at the feet, mouth with fruit at the shoulder
        let path: Vec<DVec3> = (0..=20)
            .map(|i| {
                let t = f64::from(i) / 20.0;
                v3(
                    s * (0.13 + 0.12 * t + 0.03 * (PI * t).sin()),
                    0.16 + 0.56 * t,
                    0.11 - 0.02 * (PI * t).sin(),
                )
            })
            .collect();
        join(
            &mut m,
            &crate::fair_palace_ornament::taper(&path, 0.012, 0.055, 14),
        );
        for i in 0..14 {
            let a = f64::from(i) * 2.4;
            let q = 0.045 * (f64::from(i) / 14.0).sqrt();
            join(
                &mut m,
                &ball(
                    v3(
                        s * 0.25 + q * a.cos(),
                        0.735 + 0.03 * (1.0 - q / 0.045),
                        0.11 + q * a.sin(),
                    ),
                    DVec3::splat(0.021),
                    6,
                ),
            );
        }
        // folded wings behind her: three ranks of feathers
        for (rank, (n, len, w)) in [(9, 0.62, 0.050), (8, 0.36, 0.046), (7, 0.18, 0.042)]
            .into_iter()
            .enumerate()
        {
            for i in 0..n {
                let t = f64::from(i) / f64::from(n - 1);
                let f = tongue(w, len * (1.0 - 0.25 * t), 0.01, 0.010, 0.0, 1);
                let at = v3(
                    s * (0.05 + 0.21 * t),
                    0.86 + 0.09 * (PI * t * 0.8).sin(),
                    -0.075 + 0.018 * rank as f64 - 0.02 * t,
                );
                join(
                    &mut m,
                    &turned_by(f, DMat3::from_rotation_z(PI + s * (0.03 + 0.20 * t)), at),
                );
            }
        }
    }
    Ok(m)
}

/// Figures of the reliefs of the attic, standing or striding, height 1; to be flattened against
/// the panel.
pub fn relief_figures() -> Result<Vec<PieceMesh>, String> {
    let man = |seed, pose: &PoseSpec| {
        figure(
            &PersonRecipe {
                body_fat: 0.11,
                muscle: 1.6,
                ..PersonRecipe::man(seed, 1.84, 88.0)
            },
            pose,
            Hair::Curls,
            None,
        )
    };
    let mut all = vec![];
    // the woman in the middle, upright, one hand raised
    let mut p = PoseSpec::rest();
    p.rotate_side("humerus", Left, Z, 48.0);
    p.rotate_side("humerus", Right, Z, -62.0);
    for b in ["ulna", "radius"] {
        p.rotate_side(b, Left, Z, 22.0);
        p.rotate_side(b, Right, Y, -40.0);
    }
    all.push(figure(
        &PersonRecipe {
            body_fat: 0.24,
            ..PersonRecipe::woman(3, 1.72, 63.0)
        },
        &p,
        Hair::Knot,
        Some(Dress {
            top: [0.81, 0.81],
            hem: 0.0,
            folds: 1.5,
            tied: false,
        }),
    )?);
    // a long stride with the weight on the front leg, arm thrust forward: seen from the side
    let mut p = PoseSpec::rest();
    p.rotate_side("femur", Left, X, -62.0);
    p.rotate_side("tibia", Left, X, 66.0);
    p.rotate_side("femur", Right, X, 34.0);
    p.rotate_side("tibia", Right, X, 14.0);
    p.rotate_side("talus", Right, X, -34.0);
    p.rotate("lumbar_1", X, 14.0);
    p.rotate_side("humerus", Left, Y, -84.0);
    p.rotate_side("humerus", Right, Y, 60.0);
    for b in ["ulna", "radius"] {
        p.rotate_side(b, Right, Y, -60.0);
    }
    curl_hand(&mut p, Left, 0.6);
    curl_hand(&mut p, Right, 1.0);
    all.push(man(41, &p)?);
    // on one knee, one arm over his head
    let mut p = PoseSpec::rest();
    p.rotate_side("femur", Left, X, -88.0);
    p.rotate_side("tibia", Left, X, 90.0);
    p.rotate_side("femur", Right, X, 8.0);
    p.rotate_side("tibia", Right, X, 88.0);
    p.rotate("lumbar_1", X, 10.0);
    p.rotate("skull", X, -14.0);
    p.rotate_side("humerus", Left, Y, -70.0);
    p.rotate_side("humerus", Left, Z, 50.0);
    p.rotate_side("humerus", Right, Y, 70.0);
    p.rotate_side("humerus", Right, Z, 40.0);
    for b in ["ulna", "radius"] {
        p.rotate_side(b, Left, Z, 40.0);
    }
    all.push(man(43, &p)?);
    // pulling back with both arms
    let mut p = PoseSpec::rest();
    p.rotate_side("femur", Left, X, -40.0);
    p.rotate_side("tibia", Left, X, 8.0);
    p.rotate_side("femur", Right, X, -14.0);
    p.rotate_side("tibia", Right, X, 58.0);
    p.rotate("lumbar_1", X, -16.0);
    p.rotate("skull", X, 12.0);
    for s in [Left, Right] {
        p.rotate_side("humerus", s, Y, -86.0);
        curl_hand(&mut p, s, 1.0);
    }
    all.push(man(47, &p)?);
    Ok(all)
}
