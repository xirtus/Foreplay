// SPDX-License-Identifier: MPL-2.0
//! The small algae of a warm reef.
use crate::frill::{Frill, Sheet};
use crate::mesh::{Part, Path, SeaMesh, SeaVertex, Skin};
use crate::rng::{Rng, wander};
use crate::{Dial, SeaLod, Style};
use bevy_math::{Quat, Vec3};
use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::sync::OnceLock;

/// *Halimeda*: a bush of chalky discs, each growing out of the rim of the last.
#[must_use]
pub fn halimeda(style: &Style, seed: u64, lod: SeaLod) -> SeaMesh {
    struct Disc {
        at: Vec3,
        up: Vec3,
        side: Vec3,
        size: f32,
        order: u32,
        age: f32,
        rank: f32,
    }
    let mut rng = Rng::new(seed ^ 0x4A11);
    let mut discs: Vec<Disc> = Vec::new();
    // discs in a chain; bigger discs need fewer for the same height
    let discs_up = style.times(Dial::Length) / style.times(Dial::Width);
    let tall = rng.range(8.0, 11.0) * discs_up;
    let big = 0.0125 * style.times(Dial::Width);
    let stems = style.many(9, Dial::Fullness);
    // a longer chain forks as often as a short one, not at every disc
    let forks = 0.48 * style.times(Dial::Branching) / discs_up.max(1.0);
    let most = (70.0 * discs_up.max(1.0)) as usize;
    let calm = discs_up.max(1.0).sqrt().recip();
    for stem in 0..stems {
        let a = stem as f32 * 2.4 + rng.range(-0.4, 0.4);
        let lean = 0.12
            + 0.75
                * (stem as f32 / stems as f32).sqrt()
                * rng.range(0.7, 1.2)
                * style.times(Dial::Spread);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let before = discs.len();
        // from the root outward, each disc with its own dice: a longer chain only adds to the ends
        let mut tips = VecDeque::from([(
            out * (0.004 + 0.012 * lean),
            Vec3::Y * lean.cos() + out * lean.sin(),
            Vec3::Y.cross(out),
            0_u32,
            rng.fork(stem as u64 + 50),
        )]);
        while let Some((at, up, side, order, mut rng)) = tips.pop_front() {
            let size = big * rng.range(0.75, 1.2) * if order == 0 { 0.65 } else { 1.0 };
            let age = style.aged((1.0 - order as f32 / tall) * rng.range(0.2, 1.0));
            discs.push(Disc {
                at,
                up,
                side,
                size,
                order,
                age,
                rank: rng.f(),
            });
            // the further out, the likelier it ends here, over as many discs as there are
            let out_here = ((order as f32 / tall - 0.6) / 0.5).clamp(0.0, 1.0);
            let ends = 1.0 - (1.0 - out_here).powf(1.0 / discs_up);
            if rng.f() < ends || discs.len() - before > most {
                continue;
            }
            let children = match rng.f() {
                f if f < 1.0 - forks || order == 0 => 1,
                f if f < 0.93 => 2,
                _ => 3,
            };
            for c in 0..children {
                let fan =
                    (c as f32 - (children - 1) as f32 * 0.5) * 0.85 + rng.gauss() * 0.16 * calm;
                let face = side.cross(up);
                // joints bend: sideways within the disc, a little out of it, and back to the light
                let q = Quat::from_axis_angle(face, fan)
                    * Quat::from_axis_angle(side, rng.gauss() * 0.32 * calm)
                    * Quat::from_axis_angle(up, rng.gauss() * 0.55);
                let next = (q * up + Vec3::Y * 0.12).normalize();
                let s = q * side;
                let from = at + (up * fan.cos() + side * -fan.sin()) * (size * 0.86);
                let s = (s - next * s.dot(next)).normalize();
                tips.push_back((from, next, s, order + 1, rng.fork(c)));
            }
        }
    }
    let mut mesh = SeaMesh::default();
    let (keep, rim, bigger) = lod.pick([
        (1.0, 14, 1.0),
        (1.0, 7, 1.0),
        (0.45, 4, 1.45),
        (0.09, 4, 3.0),
    ]);
    for d in &discs {
        if d.rank > keep {
            continue;
        }
        let fresh = Vec3::new(0.040, 0.062, 0.020).lerp(
            Vec3::new(0.090, 0.118, 0.030),
            (d.order as f32 / tall).min(1.0),
        );
        let bleached = Vec3::new(0.42, 0.44, 0.33);
        let color = fresh.lerp(bleached, ((d.age - 0.72) * 4.0).clamp(0.0, 0.85));
        disc(
            &mut mesh,
            d.at,
            d.up,
            d.side,
            d.size * bigger,
            rim,
            color,
            d.age * 0.9,
            d.order as f32 * 0.011,
            lod <= SeaLod::Near,
        );
    }
    mesh
}

#[allow(clippy::too_many_arguments)]
fn disc(
    mesh: &mut SeaMesh,
    at: Vec3,
    up: Vec3,
    side: Vec3,
    size: f32,
    rim: u32,
    color: Vec3,
    age: f32,
    far: f32,
    both: bool,
) {
    let face = side.cross(up);
    let middle = at + up * (size * 0.45);
    let sway = [far, at.y * 1.4, at.x * 50.0 + at.z * 31.0, 0.0];
    let hold = at.extend(0.0).to_array();
    let mut put = |p: Vec3, n: Vec3, c: f32| {
        let q = p - middle;
        mesh.put(SeaVertex {
            position: p.to_array(),
            normal: n.normalize().to_array(),
            color: (color * c).extend(0.18).to_array(),
            look: [
                q.dot(up) + far * 7.0,
                q.dot(side),
                f32::from(Skin::Chalk as u8) + age.clamp(0.0, 0.95),
                0.0,
            ],
            sway,
            hold,
        })
    };
    let ring: Vec<Vec3> = (0..rim)
        .map(|k| {
            // a kidney: narrow at the joint, wide and faintly three-lobed at the top
            let a = k as f32 / rim as f32 * TAU;
            let wide = 0.62 - 0.14 * a.cos();
            let lobes = 1.0 + 0.07 * (a * 3.0).cos();
            side * (a.sin() * size * wide * lobes) - up * (a.cos() * size * 0.5 * lobes)
        })
        .collect();
    let mut faces = Vec::new();
    for s in if both {
        &[1.0_f32, -1.0][..]
    } else {
        &[1.0][..]
    } {
        let top = put(middle + face * (size * 0.13 * s), face * *s, 1.0);
        let edge: Vec<u32> = ring
            .iter()
            .map(|r| put(middle + *r, *r / size * 1.3 + face * (s * 0.75), 1.12))
            .collect();
        faces.push((top, edge, *s));
    }
    for (top, edge, s) in faces {
        for k in 0..edge.len() {
            let n = (k + 1) % edge.len();
            if s > 0.0 {
                mesh.tri(top, edge[k], edge[n]);
            } else {
                mesh.tri(top, edge[n], edge[k]);
            }
        }
    }
}

/// A patch of turf, 10 cm across. It may stand on a wall: turn it to the rock. Many of them, turned and overlapping, make the fuzz of a rock.
#[must_use]
pub fn turf(style: &Style, seed: u64, lod: SeaLod) -> SeaMesh {
    let rng = Rng::new(seed ^ 0x7F);
    let mut mesh = SeaMesh::default();
    let (long_, soft) = (style.times(Dial::Length), style.times(Dial::Softness));
    let (count, rows, wider) = lod.pick([(700, 4, 1.0), (180, 3, 1.7), (50, 2, 3.0), (10, 1, 6.5)]);
    for k in 0..style.many(count, Dial::Fullness) as u64 {
        let mut own = rng.fork(k);
        let a = own.range(0.0, TAU);
        let r = 0.05 * own.f().sqrt();
        let heading = own.range(0.0, TAU);
        let out = Vec3::new(heading.cos(), 0.0, heading.sin());
        let long = own.range(0.005, 0.017) * (1.15 - r * 8.0) * long_;
        let curl = own.gauss() * 25.0;
        let path = Path::walk(
            Vec3::new(a.cos() * r, -0.002, a.sin() * r),
            Vec3::Y + out * own.range(0.1, 0.9),
            Vec3::Y.cross(out),
            long,
            5,
            |t| Vec3::new(-150.0 * t, curl * 5.0, curl * 3.0) * soft / long_,
        );
        let red = own.f();
        let color = if red < 0.45 {
            Vec3::new(0.115, 0.034, 0.024)
        } else if red < 0.8 {
            Vec3::new(0.105, 0.088, 0.026)
        } else {
            Vec3::new(0.055, 0.095, 0.022)
        };
        let half = own.range(0.0003, 0.0006) * wider * style.times(Dial::Width);
        let mut before = [0; 2];
        for i in 0..=rows {
            let t = i as f32 / rows as f32;
            let at = path.at(t);
            let now = [-1.0_f32, 1.0].map(|u| {
                mesh.put(SeaVertex {
                    position: (at.point + at.side * (u * half * (1.0 - 0.75 * t))).to_array(),
                    normal: (at.face + at.side * (u * 0.8) + Vec3::Y * 0.4)
                        .normalize()
                        .to_array(),
                    color: (color * (0.35 + 1.1 * t)).extend(0.45).to_array(),
                    look: [t * long, u * half, f32::from(Skin::Thread as u8), 0.0],
                    sway: [t * long, at.point.y.max(0.0) * 32.0, heading, 0.0],
                    hold: at.point.extend(0.0).to_array(),
                })
            });
            if i > 0 {
                mesh.quad(before[0], before[1], now[1], now[0]);
            }
            before = now;
        }
    }
    mesh
}

/// *Ulva*: a rosette of film-thin sheets, ruffled by their own growth.
#[must_use]
pub fn sea_lettuce(style: &Style, seed: u64, lod: SeaLod) -> SeaMesh {
    static SHEETS: OnceLock<[Sheet; 4]> = OnceLock::new();
    let sheets = SHEETS.get_or_init(|| {
        [0, 1, 2, 3].map(|k| {
            Frill {
                length: 0.17,
                half_width: 0.050,
                outline: |t| {
                    0.08 + 0.92
                        * (t * 1.35).min(1.0).powf(0.8)
                        * (1.0 - ((t - 0.45) / 0.55).max(0.0).powi(2) * 0.93)
                            .max(0.0)
                            .sqrt()
                },
                excess: 0.95,
                edge: 1.7,
                crown: 0.8,
                stiff: 0.25,
                grid: [23, 37],
            }
            .grow(k + 11)
        })
    });
    let rng = Rng::new(seed ^ 0x0177A);
    let mut mesh = SeaMesh::default();
    let cut = lod.pick([[20, 34], [10, 14], [4, 5], [2, 2]]);
    let bigger = style.times(Dial::Length);
    let sheets_up = style.many(8, Dial::Fullness) as u64;
    for k in 0..sheets_up {
        let mut own = rng.fork(k);
        let rank = own.f();
        if k > 1 && rank > lod.pick([1.0, 1.0, 0.8, 0.45]) {
            continue;
        }
        let a = k as f32 * 2.4 + own.range(-0.5, 0.5);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        // more sheets stand closer, not further over
        let lean =
            0.15 + k as f32 * 0.14 * 8.0 / sheets_up.max(8) as f32 * style.times(Dial::Spread);
        let long = own.range(0.11, 0.19) * bigger;
        let droop = own.range(1.0, 5.0) * style.times(Dial::Softness) / bigger;
        let veer = own.gauss() * 3.0 / bigger;
        let path = Path::walk(
            out * 0.006 - Vec3::Y * 0.004,
            Vec3::Y * lean.cos() + out * lean.sin(),
            Vec3::Y.cross(out),
            long,
            20,
            |t| Vec3::new(-droop * (0.4 + t), veer, veer * 1.5),
        );
        let green = Vec3::new(0.045, 0.092, 0.010).lerp(Vec3::new(0.090, 0.135, 0.014), own.f())
            * own.range(0.8, 1.1);
        let part = Part {
            skin: Skin::Film,
            age: 0.0,
            color: green,
            thin: 0.9,
            phase: a,
            afloat: 0.0,
        };
        let sheet = &sheets[(own.next_u64() % 4) as usize];
        mesh.blade(
            &path,
            sheet,
            {
                let wide = own.range(0.75, 1.15) * bigger;
                [
                    wide * style.times(Dial::Width),
                    wide * style.times(Dial::Ruffle),
                ]
            },
            cut,
            &part,
            |u, t| {
                // the rim is where it sheds its spores: paler, and torn
                let rim = (u.abs().powi(4)).max(((t - 0.8) * 5.0).max(0.0));
                (
                    green * (0.75 + 0.45 * t) + Vec3::new(0.07, 0.08, 0.02) * rim,
                    0.9,
                    style.aged(rim * 0.6),
                )
            },
            |t, p| {
                (
                    [t * long, p.y.max(0.0) * 7.0, a, 0.010 * t * t],
                    p.extend(0.0).to_array(),
                )
            },
        );
    }
    mesh
}

/// *Padina*: thin fans rolled into cups, with a chalky band every few millimetres.
#[must_use]
pub fn peacocks_tail(style: &Style, seed: u64, lod: SeaLod) -> SeaMesh {
    let rng = Rng::new(seed ^ 0x9AD1);
    let mut mesh = SeaMesh::default();
    let [around, rows] = lod.pick([[40, 22], [14, 8], [6, 4], [4, 2]]);
    let fans = style.many(7, Dial::Fullness) as u64;
    let bigger = style.times(Dial::Length);
    for k in 0..fans {
        let mut own = rng.fork(k);
        if k as f32 >= lod.pick([1.0, 1.0, 1.0, 0.6]) * fans as f32 {
            continue;
        }
        let a = k as f32 * 2.4 + own.range(-0.4, 0.4);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let root = out
            * (0.004 + 0.022 * style.times(Dial::Spread) * (k as f32 / fans as f32).sqrt())
            - Vec3::Y * 0.003;
        let long = own.range(0.035, 0.075) * bigger;
        // a flat fan of this angle rolled round this much of a circle stands up as part of a cone
        let sector = own.range(2.1, 3.3);
        let roll = own.range(3.9, 6.0) * style.times(Dial::Ruffle);
        let open = (sector / roll).clamp(0.2, 0.92).asin();
        let tilt = Quat::from_axis_angle(
            Vec3::Y.cross(out).normalize(),
            own.range(0.15, 0.75) * style.times(Dial::Spread),
        );
        let wave = own.next_u64() as u32;
        let tan = Vec3::new(0.165, 0.120, 0.045) * own.range(0.8, 1.2);
        let first = mesh.vertices.len() as u32;
        let point = |t: f32, u: f32| {
            let b = u * roll * 0.5 + a;
            // the rim rolls inward, and grows in uneven lobes
            let corner = (1.0 - 0.75 * u.abs().powi(5)).max(0.0).sqrt();
            let r = long * t * (corner + 0.13 * t * wander(u * 3.0, wave));
            let lip = ((t - 0.86) / 0.14).max(0.0);
            let flare = open + 0.35 * t * t + 0.10 * t * wander(u * 5.0 + 9.0, wave ^ 5);
            let c = Vec3::new(b.cos(), 0.0, b.sin());
            root + tilt
                * ((c * flare.sin() + Vec3::Y * flare.cos()) * r - c * (lip * lip * long * 0.10))
        };
        for i in 0..=rows {
            let t = 0.05 + 0.95 * i as f32 / rows as f32;
            for j in 0..=around {
                let u = j as f32 / around as f32 * 2.0 - 1.0;
                let p = point(t, u);
                let e = 0.01;
                let n = (point(t, u + e) - point(t, u - e))
                    .cross(point(t + e, u) - point(t - e, u))
                    .normalize_or(Vec3::Y);
                mesh.put(SeaVertex {
                    position: p.to_array(),
                    normal: n.to_array(),
                    color: (tan * (0.7 + 0.5 * t)).extend(0.5).to_array(),
                    look: [
                        t * long,
                        u * sector * 0.5 * t * long,
                        f32::from(Skin::Banded as u8) + 0.5,
                        0.0,
                    ],
                    sway: [t * long, p.y.max(0.0) * 4.0, a, 0.0],
                    hold: p.extend(0.0).to_array(),
                });
                if i > 0 && j > 0 {
                    let w = around as u32 + 1;
                    let here = first + i as u32 * w + j as u32;
                    mesh.quad(here - w - 1, here - w, here, here - 1);
                }
            }
        }
    }
    mesh
}
