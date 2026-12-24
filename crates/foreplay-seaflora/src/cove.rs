// SPDX-License-Identifier: MPL-2.0
//! What grows under giant kelp on cold rock: two brown kelps that stand on stalks of their own,
//! and in their shade the red algae, from broad sheets to stony pink twigs.
use crate::SeaLod;
use crate::frill::{Frill, Sheet};
use crate::mesh::{Part, Path, Place, SeaMesh, SeaVertex, Skin};
use crate::rng::{Rng, wander};
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;
use std::sync::OnceLock;

const BROWN: Vec3 = Vec3::new(0.088, 0.037, 0.009);
const AMBER: Vec3 = Vec3::new(0.172, 0.077, 0.013);
const BARK: Vec3 = Vec3::new(0.062, 0.034, 0.018);

/// A stiff stalk, and how the plant on it bends.
struct Stalk {
    path: Path,
    /// Radians its top leans over in a full stream.
    lean: f32,
    phase: f32,
}

impl Stalk {
    fn new(rng: &mut Rng, long: f32, lean: f32) -> Self {
        let a = rng.range(0.0, TAU);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        // it leans out of the shade and then straightens up
        let tilt = rng.range(0.10, 0.38);
        let (wave, bend) = (rng.next_u64() as u32, rng.range(0.8, 1.5));
        let path = Path::walk(
            Vec3::Y * -0.01,
            Vec3::Y + out * tilt,
            Vec3::Y.cross(out),
            long,
            14,
            |t| {
                Vec3::new(
                    tilt * bend + 0.45 * wander(t * 2.5, wave),
                    0.55 * wander(t * 2.5 + 7.0, wave),
                    0.0,
                ) / long
            },
        );
        Self {
            path,
            lean,
            phase: a,
        }
    }

    fn sway(&self, t: f32) -> [f32; 4] {
        [t * self.path.length(), self.lean * t, self.phase, 0.0]
    }

    /// The stalk itself, thick at the foot, on a small fist of forked roots.
    fn draw(&self, mesh: &mut SeaMesh, rng: &mut Rng, thick: [f32; 2], lod: SeaLod) {
        let part = Part {
            skin: Skin::Stem,
            age: 0.5,
            color: BARK,
            thin: 0.0,
            phase: self.phase,
            afloat: 0.0,
        };
        let (sides, rings) = lod.pick([(10, 15), (6, 8), (3, 4), (2, 3)]);
        let wider = lod.pick([1.0, 1.0, 1.2, 2.2]);
        self.path_tube(mesh, &part, sides, rings, |t| {
            // rings of growth make it faintly knobbly
            wider
                * (thick[0] + (thick[1] - thick[0]) * t.powf(0.6))
                * (1.0 + 0.06 * (t * 61.0).sin())
        });
        let count = lod.pick([22, 12, 0, 0]);
        for k in 0..count {
            let a = k as f32 * 2.4 + rng.range(-0.4, 0.4);
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let from = Vec3::Y * (0.008 + 0.040 * k as f32 / count as f32) + out * thick[0] * 0.6;
            let reach = thick[0] * rng.range(2.2, 4.2);
            let mid = from + out * (reach * 0.55) + Vec3::Y * 0.004;
            let part = Part {
                color: BARK.lerp(AMBER, 0.55 * rng.f()),
                ..part
            };
            for s in [-1.0_f32, 1.0] {
                let turned = Quat::from_rotation_y(s * rng.range(0.2, 0.6)) * out;
                let claw = Path::through(&[
                    from,
                    mid,
                    mid + turned * (reach * 0.5) - Vec3::Y * (mid.y * 0.8),
                    mid + turned * (reach * 0.7) - Vec3::Y * (mid.y + 0.012),
                ]);
                let (sides, rings) = lod.pick([(6, 7), (3, 4), (0, 0), (0, 0)]);
                mesh.tube(
                    &claw,
                    sides,
                    rings,
                    &part,
                    |t| thick[0] * 0.30 * (1.0 - 0.6 * t),
                    |_, p| ([0.0; 4], p.extend(0.0).to_array()),
                );
            }
        }
    }

    fn path_tube(
        &self,
        mesh: &mut SeaMesh,
        part: &Part,
        sides: u32,
        rings: usize,
        radius: impl Fn(f32) -> f32,
    ) {
        mesh.tube(&self.path, sides, rings, part, radius, |t, p| {
            (self.sway(t), p.extend(0.0).to_array())
        });
    }
}

/// One strap of a brown kelp: where it hangs, which way it goes, how far it bends.
struct Strap {
    t: f32,
    root: Vec3,
    along: Vec3,
    long: f32,
    /// How wide against the sheet it is cut from.
    wide: f32,
    droop: f32,
    color: Vec3,
    age: f32,
}

fn strap(
    mesh: &mut SeaMesh,
    stalk: &Stalk,
    rng: &mut Rng,
    s: &Strap,
    sheet: &Sheet,
    cut: [usize; 2],
) {
    let at = stalk.path.at(s.t).point;
    let along = s.along.normalize_or(Vec3::Y);
    let azimuth = along.z.atan2(along.x);
    let side = Vec3::Y.cross(along).normalize_or(Vec3::X);
    let (veer, twist) = (rng.gauss() * 0.5, rng.gauss() * 0.9);
    let wave = rng.next_u64() as u32;
    let path = Path::walk(s.root, along, side, s.long, 18, |t| {
        // it arches over by its own weight; near the tip it hangs and the water lifts it a little
        Vec3::new(
            s.droop * (1.5 - 1.7 * t) + 1.1 * wander(t * 3.0, wave),
            veer,
            twist,
        ) / s.long
    });
    let part = Part {
        skin: Skin::Leather,
        age: 0.0,
        color: s.color,
        thin: 0.6,
        phase: azimuth,
        afloat: 0.0,
    };
    let base = stalk.sway(s.t);
    let worn = rng.range(0.0, 0.35);
    mesh.blade(
        &path,
        sheet,
        s.wide,
        cut,
        &part,
        |u, t| {
            // thick at the base, thin and paler to the rim, frayed at the end
            let pale = ((t - 1.0 + worn) * 3.0).clamp(0.0, 1.0);
            let c = s.color * (0.62 + 0.45 * t + 0.14 * u.abs());
            (
                c.lerp(Vec3::new(0.21, 0.15, 0.06), pale * 0.7),
                0.35 + 0.4 * t,
                s.age * t,
            )
        },
        |t, p| {
            (
                [base[0], base[1], azimuth, 0.045 * s.long * t * t],
                at.extend(p.distance(at)).to_array(),
            )
        },
    );
}

/// *Laminaria setchellii*: a round stalk, and one leathery blade that the swell has split into
/// straps like the fingers of a hand.
#[must_use]
pub fn oarweed(seed: u64, lod: SeaLod) -> SeaMesh {
    static SHEETS: OnceLock<[Sheet; 5]> = OnceLock::new();
    let sheets = SHEETS.get_or_init(|| {
        [0, 1, 2, 3, 4].map(|k| {
            Frill {
                length: 0.50,
                half_width: 0.030,
                outline: |t| {
                    (0.24 + 2.6 * t).min(1.0).powf(0.8)
                        * (1.0 - ((t - 0.45) / 0.55).max(0.0).powf(2.6))
                            .max(0.0)
                            .powf(0.6)
                },
                excess: 0.085,
                edge: 2.0,
                crown: 0.0,
                stiff: 0.9,
                grid: [9, 45],
            }
            .grow(k * 5 + 2)
        })
    });
    let mut rng = Rng::new(seed ^ 0x0A2);
    let mut mesh = SeaMesh::default();
    let tall = rng.range(0.32, 0.72);
    let stalk = Stalk::new(&mut rng, tall, 0.55);
    stalk.draw(&mut mesh, &mut rng.fork(1), [0.0125, 0.0070], lod);
    let top = stalk.path.at(1.0);
    let straps = rng.range(9.0, 14.0) as u32;
    let fresh = BROWN.lerp(AMBER, rng.f());
    let palm = rng.range(0.0, TAU);
    let across = Quat::from_axis_angle(top.along, palm) * top.side;
    let through = across.cross(top.along);
    for k in 0..straps {
        let mut own = rng.fork(100 + u64::from(k));
        let u = (k as f32 + 0.5) / straps as f32 * 2.0 - 1.0;
        // coarse levels keep every second or third finger and widen it
        let every = lod.pick([1, 1, 2, 4]);
        if k % every != 0 {
            continue;
        }
        let fan = u * 0.95 + own.range(-0.06, 0.06);
        let along = top.along * fan.cos()
            + across * fan.sin()
            + through * (own.range(-0.34, 0.34) + 0.10 * u * u);
        let s = Strap {
            t: 1.0,
            // the fingers leave a common palm
            root: top.point - top.along * 0.006 + across * (u * 0.005),
            along,
            long: tall.sqrt() * own.range(0.58, 0.86) * (1.0 - 0.22 * u * u),
            wide: own.range(0.75, 1.3) * lod.pick([1.0, 1.0, 1.55, 2.6]),
            droop: own.range(0.6, 1.9) * (0.5 + 0.7 * u.abs()),
            color: fresh * own.range(0.85, 1.15),
            age: own.range(0.0, 0.4),
        };
        let sheet = &sheets[(own.next_u64() % 5) as usize];
        strap(
            &mut mesh,
            &stalk,
            &mut own,
            &s,
            sheet,
            lod.pick([[6, 26], [2, 9], [1, 5], [1, 3]]),
        );
    }
    mesh
}

/// *Pterygophora californica*: a woody trunk, with two rows of straps like the leaves of a palm
/// and a longer one in the middle. It can live for twenty years.
#[must_use]
pub fn walking_kelp(seed: u64, lod: SeaLod) -> SeaMesh {
    static SHEETS: OnceLock<[Sheet; 5]> = OnceLock::new();
    let sheets = SHEETS.get_or_init(|| {
        [0, 1, 2, 3, 4].map(|k| {
            Frill {
                length: 0.42,
                half_width: 0.024,
                outline: |t| {
                    (0.16 + 4.2 * t).min(1.0).powf(0.8)
                        * (1.0 - ((t - 0.40) / 0.60).max(0.0).powf(2.3))
                            .max(0.0)
                            .powf(0.7)
                },
                excess: 0.075,
                edge: 1.8,
                crown: 0.0,
                stiff: 1.0,
                grid: [9, 45],
            }
            .grow(k * 3 + 40)
        })
    });
    let mut rng = Rng::new(seed ^ 0x97E);
    let mut mesh = SeaMesh::default();
    let tall = rng.range(0.55, 1.15);
    let stalk = Stalk::new(&mut rng, tall, 0.42);
    stalk.draw(&mut mesh, &mut rng.fork(1), [0.0170, 0.0085], lod);
    let palm = rng.range(0.0, TAU);
    let fresh = BROWN.lerp(AMBER, rng.f() * 0.8);
    let pairs = rng.range(10.0, 15.0) as u32;
    let crown = 0.20 / tall;
    let cut = lod.pick([[6, 24], [2, 8], [1, 5], [1, 3]]);
    for k in 0..pairs * 2 {
        let mut own = rng.fork(200 + u64::from(k));
        let every = lod.pick([1, 1, 2, 5]);
        if k % every != 0 {
            continue;
        }
        let f = (k as f32 / (pairs * 2) as f32).min(1.0);
        let t = 1.0 - crown * (1.0 - f);
        let at = stalk.path.at(t);
        let side = if (k / every).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let across =
            Quat::from_axis_angle(at.along, palm + own.range(-0.35, 0.35)) * at.side * side;
        // the low ones stand out, the top ones reach up
        let along = across + at.along * (0.25 + 1.2 * f + own.range(-0.1, 0.2));
        let s = Strap {
            t,
            root: at.point + across * 0.005,
            along,
            long: own.range(0.32, 0.48) * (1.0 - 0.25 * (f - 0.4).abs()),
            wide: own.range(0.85, 1.35) * lod.pick([1.0, 1.0, 1.6, 3.4]),
            droop: own.range(0.9, 2.2),
            color: fresh * own.range(0.82, 1.15),
            age: own.range(0.0, 0.5) * (1.0 - f),
        };
        let sheet = &sheets[(own.next_u64() % 5) as usize];
        strap(&mut mesh, &stalk, &mut own, &s, sheet, cut);
    }
    let mut own = rng.fork(300);
    let top = stalk.path.at(1.0);
    let s = Strap {
        t: 1.0,
        root: top.point,
        along: top.along + top.side * own.range(-0.3, 0.3),
        long: own.range(0.45, 0.65),
        wide: 1.35 * lod.pick([1.0, 1.0, 1.3, 2.2]),
        droop: own.range(1.6, 2.4),
        color: fresh * 1.1,
        age: 0.1,
    };
    strap(&mut mesh, &stalk, &mut own, &s, &sheets[0], cut);
    mesh
}

/// *Chondracanthus*, Turkish towel: broad wine red sheets, thick as felt and rough with nubs.
#[must_use]
pub fn red_sheet(seed: u64, lod: SeaLod) -> SeaMesh {
    static SHEETS: OnceLock<[Sheet; 5]> = OnceLock::new();
    let sheets = SHEETS.get_or_init(|| {
        [0, 1, 2, 3, 4].map(|k| {
            Frill {
                length: 0.24,
                half_width: 0.058,
                outline: |t| {
                    (0.05 + 0.95 * (t * 1.9).min(1.0).powf(1.1))
                        * (1.0 - ((t - 0.5) / 0.5).max(0.0).powf(2.4) * 0.97).max(0.0).sqrt()
                        // no two sides of a torn sheet are alike, but a notch or two will do
                        * (1.0 - 0.13 * (0.5 + 0.5 * (t * 21.0).sin()) * t)
                },
                excess: 0.42,
                edge: 2.0,
                crown: 0.6,
                stiff: 0.6,
                grid: [19, 35],
            }
            .grow(k * 9 + 5)
        })
    });
    let rng = Rng::new(seed ^ 0x2ED);
    let mut mesh = SeaMesh::default();
    let cut = lod.pick([[16, 30], [6, 10], [3, 4], [2, 2]]);
    for k in 0..7_u64 {
        let mut own = rng.fork(k);
        let rank = own.f();
        if k > 1 && rank > lod.pick([1.0, 1.0, 0.75, 0.3]) {
            continue;
        }
        let a = k as f32 * 2.4 + own.range(-0.5, 0.5);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let lean = 0.10 + k as f32 * 0.16;
        let long = own.range(0.13, 0.30) * (1.0 - 0.05 * k as f32);
        let (droop, veer) = (own.range(0.4, 1.9), own.gauss() * 0.5);
        let path = Path::walk(
            out * 0.006 - Vec3::Y * 0.004,
            Vec3::Y * lean.cos() + out * lean.sin(),
            Vec3::Y.cross(out),
            long,
            18,
            |t| Vec3::new(droop * (0.3 + 1.2 * t), veer, veer * 2.0) / long,
        );
        let wine = Vec3::new(0.095, 0.007, 0.013).lerp(Vec3::new(0.120, 0.022, 0.014), own.f())
            * own.range(0.75, 1.15);
        let part = Part {
            skin: Skin::Nubbed,
            age: 0.0,
            color: wine,
            thin: 0.6,
            phase: a,
            afloat: 0.0,
        };
        let first = mesh.vertices.len();
        let wide = own.range(0.75, 1.2) * long / 0.22;
        let sheet = &sheets[(own.next_u64() % 5) as usize];
        mesh.blade(
            &path,
            sheet,
            wide,
            cut,
            &part,
            |u, t| {
                let rim = u.abs().powi(3).max(((t - 0.8) * 5.0).max(0.0));
                (
                    wine * (0.65 + 0.4 * t + 0.35 * rim),
                    0.45 + 0.3 * rim,
                    0.3 * t,
                )
            },
            |t, p| {
                (
                    [t * long, p.y.max(0.0) * 3.2, a, 0.010 * t * t],
                    p.extend(0.0).to_array(),
                )
            },
        );
        if lod == SeaLod::Hero {
            nubs(&mut mesh, first, &mut own);
        }
    }
    mesh
}

/// The nubs that make Turkish towel rough: little spikes on both faces.
fn nubs(mesh: &mut SeaMesh, first: usize, rng: &mut Rng) {
    let end = mesh.vertices.len();
    for i in first..end {
        let v = mesh.vertices[i];
        for s in [-1.0_f32, 1.0] {
            // none on the stalk
            if rng.f() < 0.35 || v.look[0] < 0.03 {
                continue;
            }
            let n = Vec3::from(v.normal) * s;
            let side = n.any_orthonormal_vector();
            let other = n.cross(side);
            let shift = side * rng.gauss() * 0.0025 + other * rng.gauss() * 0.0025;
            let foot = Vec3::from(v.position) + shift - n * 0.0008;
            let high = rng.range(0.0018, 0.0036);
            let ring = [0.0_f32, 2.1, 4.2].map(|a| {
                let out = side * a.cos() + other * a.sin();
                mesh.put(SeaVertex {
                    position: (foot + out * 0.0010).to_array(),
                    normal: (out + n * 0.3).normalize().to_array(),
                    ..v
                })
            });
            let [r, g, b, thin] = v.color;
            let tip = mesh.put(SeaVertex {
                position: (foot + n * high + shift * 0.6).to_array(),
                normal: n.to_array(),
                color: [r * 1.5 + 0.02, g * 1.5 + 0.012, b * 1.5 + 0.010, thin],
                ..v
            });
            for k in 0..3 {
                mesh.tri(ring[k], ring[(k + 1) % 3], tip);
            }
        }
    }
}

/// A flat twig between two places: the last pieces of a feathery plant.
#[allow(clippy::too_many_arguments)]
fn sliver(
    mesh: &mut SeaMesh,
    [from, to]: [Vec3; 2],
    face: Vec3,
    [low, high]: [f32; 2],
    [c0, c1]: [Vec3; 2],
    along: f32,
    tall: f32,
    phase: f32,
) {
    let run = to - from;
    let side = run.cross(face).normalize_or(Vec3::X);
    let mut put = |p: Vec3, half: f32, u: f32, c: Vec3, x: f32| {
        mesh.put(SeaVertex {
            position: (p + side * (half * u)).to_array(),
            normal: (face + side * (u * 0.5)).normalize().to_array(),
            color: c.extend(0.65).to_array(),
            look: [x, half * u, f32::from(Skin::Thread as u8), 0.0],
            sway: [
                x,
                p.y.max(0.0) / tall * 0.75,
                phase,
                0.003 * p.y.max(0.0) / tall,
            ],
            hold: p.extend(0.0).to_array(),
        })
    };
    let end = along + run.length();
    let (a, b) = (
        put(from, low, -1.0, c0, along),
        put(from, low, 1.0, c0, along),
    );
    if high <= 0.0 {
        let tip = put(to, 0.0, 0.0, c1, end);
        mesh.tri(a, b, tip);
    } else {
        let (c, d) = (put(to, high, 1.0, c1, end), put(to, high, -1.0, c1, end));
        mesh.quad(a, b, c, d);
    }
}

/// *Plocamium*, sea comb: crimson bushes that branch in one plane, over and over, with the
/// smallest twigs in rows like the teeth of a comb.
#[must_use]
pub fn sea_comb(seed: u64, lod: SeaLod) -> SeaMesh {
    let mut rng = Rng::new(seed ^ 0x3E0C);
    let mut mesh = SeaMesh::default();
    let tall = rng.range(0.09, 0.15);
    let dark = Vec3::new(0.120, 0.008, 0.016);
    let bright = Vec3::new(0.300, 0.022, 0.035).lerp(Vec3::new(0.260, 0.022, 0.065), rng.f());
    let axes = 9;
    let wider = lod.pick([1.0, 1.5, 4.2, 9.0]);
    let depth = lod.pick([3, 2, 1, 1]);
    // branches still to grow: from, along, side, length, order, metres from the root
    let mut todo = Vec::new();
    for k in 0..axes {
        let mut own = rng.fork(k);
        if k % lod.pick([1, 1, 1, 2]) != 0 {
            continue;
        }
        let a = k as f32 * 2.4 + own.range(-0.5, 0.5);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let lean = 0.15 + 0.85 * (k as f32 / axes as f32).sqrt();
        let along = Vec3::Y * lean.cos() + out * lean.sin();
        let turn = Quat::from_axis_angle(along, own.range(-0.9, 0.9));
        let long = tall * own.range(0.75, 1.1);
        todo.push((
            out * 0.003,
            along,
            turn * Vec3::Y.cross(out).normalize(),
            long,
            0,
            0.0,
            own,
        ));
    }
    while let Some((from, along, side, long, order, far, mut own)) = todo.pop() {
        let pieces = match (order, lod) {
            (0, SeaLod::Hero | SeaLod::Near) => 18,
            (0, SeaLod::Middle) => 5,
            (0, SeaLod::Far) => 2,
            (1, SeaLod::Hero) => 12,
            (1, SeaLod::Near) => 7,
            (2, SeaLod::Hero) => 6,
            (2, _) => 2,
            _ => 1,
        };
        let (mut p, mut dir) = (from, along);
        let half = [0.00085, 0.00055, 0.00038, 0.00030][order as usize] * wider;
        let piece = long / pieces as f32;
        let wave = own.next_u64() as u32;
        for i in 0..pieces {
            let t = (i + 1) as f32 / pieces as f32;
            let face = side.cross(dir).normalize_or(Vec3::Z);
            // it curves in its own plane and hardly out of it
            let bend = Quat::from_axis_angle(face, 0.14 * wander(t * 4.0, wave))
                * Quat::from_axis_angle(side, 0.12 * wander(t * 3.0 + 5.0, wave));
            dir = (bend * dir).normalize();
            let to = p + dir * piece;
            let tone = |p: Vec3| {
                let light = (p.y / tall).clamp(0.0, 1.0) * 0.7 + 0.12 * order as f32;
                dark.lerp(bright, light.min(1.0))
            };
            let end = if i + 1 == pieces {
                0.0
            } else {
                half * (1.0 - 0.6 * t)
            };
            let begin = half * (1.0 - 0.6 * (t - 1.0 / pieces as f32));
            sliver(
                &mut mesh,
                [p, to],
                face,
                [begin, end],
                [tone(p), tone(to)],
                far + long * t,
                tall,
                wave as f32 % 6.0,
            );
            if order < depth && i + 1 < pieces {
                // coarse axes still carry as many twigs
                let twigs = if order == 0 {
                    lod.pick([1, 1, 3, 3])
                } else {
                    1
                };
                for w in 0..twigs {
                    let s = if (i * twigs + w) % 2 == 0 { 1.0 } else { -1.0 };
                    let open = own.range(0.45, 0.78) * s;
                    let next = Quat::from_axis_angle(face, open) * dir;
                    let q = Quat::from_axis_angle(next, own.gauss() * 0.55);
                    let share = [0.46, 0.30, 0.34][order as usize];
                    let long = long * share * (1.0 - 0.72 * t) * own.range(0.75, 1.2)
                        + [0.016, 0.0045, 0.0018][order as usize];
                    let at = p.lerp(to, w as f32 / twigs as f32);
                    let sides = q * (side - next * side.dot(next)).normalize_or(side);
                    let fork = own.fork((i * 4 + w) as u64);
                    todo.push((at, next, sides, long, order + 1, far + long * t, fork));
                }
            }
            p = to;
        }
    }
    mesh
}

/// *Calliarthron*, bead coral weed: a red alga that has turned to stone, all but its joints.
#[must_use]
pub fn coral_weed(seed: u64, lod: SeaLod) -> SeaMesh {
    let mut rng = Rng::new(seed ^ 0xCA11);
    let mut mesh = SeaMesh::default();
    let axes = 8;
    let bead = 0.0062;
    let tall = rng.range(12.0, 17.0);
    let pink = Vec3::new(0.330, 0.105, 0.150).lerp(Vec3::new(0.260, 0.085, 0.160), rng.f());
    let white = Vec3::new(0.62, 0.52, 0.50);
    for k in 0..axes {
        let mut own = rng.fork(k);
        if k % lod.pick([1, 1, 1, 2]) != 0 {
            continue;
        }
        let a = k as f32 * 2.4 + own.range(-0.5, 0.5);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let lean = 0.12 + 0.95 * (k as f32 / axes as f32).sqrt();
        let along = Vec3::Y * lean.cos() + out * lean.sin();
        let turn = Quat::from_axis_angle(along, own.range(-1.2, 1.2));
        let side = turn * Vec3::Y.cross(out).normalize();
        let count = (tall * own.range(0.75, 1.1)) as u32;
        // a chain and the chains that leave it: from, along, side, beads, first bead of the parent
        let mut chains = vec![(out * 0.004 - Vec3::Y * 0.002, along, side, count, 0_u32)];
        while let Some((from, along, side, beads, before)) = chains.pop() {
            let main = before == 0;
            let wave = own.next_u64() as u32;
            let (mut p, mut dir) = (from, along);
            let mut line = vec![p];
            for i in 0..beads {
                let t = i as f32 / beads as f32;
                let face = side.cross(dir).normalize_or(Vec3::Z);
                let q = Quat::from_axis_angle(face, 0.16 * wander(i as f32 * 0.9, wave))
                    * Quat::from_axis_angle(side, 0.13 * wander(i as f32 * 0.7 + 3.0, wave));
                dir = (q * dir + Vec3::Y * 0.03).normalize();
                let size = bead
                    * if main {
                        1.0 - 0.35 * t
                    } else {
                        0.80 - 0.25 * t
                    };
                let to = p + dir * size;
                let far = (before + i) as f32 * bead;
                let last = i + 1 == beads;
                let tone = pink * (0.55 + 0.6 * ((before + i) as f32 / tall).min(1.0));
                let tone = if last { tone.lerp(white, 0.75) } else { tone };
                if lod <= SeaLod::Near {
                    let shape = [p, to, side, face];
                    stone_bead(&mut mesh, shape, size, tone, far, last, lod);
                }
                if main && i >= 2 && !last {
                    for s in [-1.0_f32, 1.0] {
                        if own.f() < 0.22 {
                            continue;
                        }
                        let next = Quat::from_axis_angle(face, s * own.range(0.55, 0.85)) * dir;
                        let beads = ((1.0 - t) * 6.5 * own.range(0.6, 1.2)) as u32 + 1;
                        chains.push((p + dir * (size * 0.8), next, side, beads, before + i + 1));
                    }
                }
                p = to;
                line.push(p);
            }
            if lod >= SeaLod::Middle && (main || lod == SeaLod::Middle) {
                let end = line[line.len() - 1];
                let mid = line[line.len() / 2];
                let face = side.cross(along).normalize_or(Vec3::Z);
                let half = lod.pick([0.0, 0.0, 0.0030, 0.0150]);
                let tone = |n: u32| pink * (0.55 + 0.6 * ((before + n) as f32 / tall).min(1.0));
                let far = before as f32 * bead;
                let high = tall * bead;
                if main {
                    sliver(
                        &mut mesh,
                        [from, mid],
                        face,
                        [half * 0.6, half],
                        [tone(0), tone(beads / 2)],
                        far,
                        high,
                        a,
                    );
                    sliver(
                        &mut mesh,
                        [mid, end],
                        face,
                        [half, half * 0.6],
                        [tone(beads / 2), pink.lerp(white, 0.4)],
                        far,
                        high,
                        a,
                    );
                } else {
                    sliver(
                        &mut mesh,
                        [from, end],
                        face,
                        [half * 0.8, half * 0.6],
                        [tone(0), pink.lerp(white, 0.4)],
                        far,
                        high,
                        a,
                    );
                }
            }
        }
    }
    mesh
}

/// One stony segment: narrow at the joint, wide and flat at the shoulders.
fn stone_bead(
    mesh: &mut SeaMesh,
    [from, to, side, face]: [Vec3; 4],
    size: f32,
    color: Vec3,
    far: f32,
    last: bool,
    lod: SeaLod,
) {
    let hero = lod == SeaLod::Hero;
    let sides = if hero { 6 } else { 3 };
    let shape: &[(f32, f32)] = if hero {
        &[
            (0.0, 0.17),
            (0.25, 0.225),
            (0.72, 0.315),
            (0.92, 0.27),
            (1.0, 0.13),
        ]
    } else {
        &[(0.0, 0.22), (0.96, 0.36)]
    };
    let along = (to - from).normalize_or(Vec3::Y);
    let side = (side - along * side.dot(along)).normalize_or(along.any_orthonormal_vector());
    let mut before = 0;
    for (r, &(t, wide)) in shape.iter().enumerate() {
        let at = Place {
            point: from.lerp(to, t),
            along,
            side,
            face,
        };
        let first = mesh.vertices.len() as u32;
        let wide = if last && t > 0.5 { wide * 0.6 } else { wide };
        for k in 0..sides {
            let a = k as f32 / sides as f32 * TAU;
            let out = at.side * a.cos() + at.face * (a.sin() * 0.68);
            let p = at.point + out * (wide * size);
            let cap = if hero { (t - 0.55) * 2.0 } else { 0.0 };
            mesh.put(SeaVertex {
                position: p.to_array(),
                normal: (out + along * cap).normalize_or(along).to_array(),
                // the joints between the stones are dark
                color: (color * if (0.1..=0.97).contains(&t) { 1.0 } else { 0.55 })
                    .extend(0.1)
                    .to_array(),
                look: [
                    far + t * size,
                    a * wide * size,
                    f32::from(Skin::Chalk as u8),
                    0.0,
                ],
                sway: [far, p.y.max(0.0) * 2.2, far * 90.0, 0.0],
                hold: p.extend(0.0).to_array(),
            });
        }
        if r > 0 {
            for k in 0..sides {
                let n = (k + 1) % sides;
                mesh.quad(before + k, before + n, first + n, first + k);
            }
        }
        before = first;
    }
}
