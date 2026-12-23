// SPDX-License-Identifier: MPL-2.0
//! Wheels, axleboxes, springs, brakes, and the bogies they make up.
//!
//! A bogie stands with its middle at the origin and the top of the rails at `y = 0`. Each
//! wheelset is a bone called `axle 0`, `axle 1`, whose origin is the middle of the axle: turn it
//! about `x`.

use crate::look::{Finish, of};
use crate::model::*;
use bevy_math::{Affine3A, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Between the backs of the tyres on standard gauge.
pub const BACK_TO_BACK: f32 = 1.360;

/// What fills a wheel between hub and tyre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Centre {
    /// Forged spokes; an oval section, this wide at the hub.
    Spokes { count: u32, wide: f32 },
    /// A rolled dished plate.
    Plate,
    /// Teak segments held by iron rings, quiet under a sleeping car.
    Wood,
}

/// A wheel on its axle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelSpec {
    /// At the tread.
    pub radius: f32,
    pub width: f32,
    pub flange: f32,
    /// Thickness of the tyre.
    pub tyre: f32,
    pub hub: f32,
    pub centre: Centre,
    pub axle: f32,
    /// How far the axle sticks out past the wheel's outer face; 0 for frames inside the wheels.
    pub journal: f32,
    /// Colour of the wheel centre.
    pub paint: Finish,
}

impl WheelSpec {
    /// Carrying wheel of a passenger car.
    #[must_use]
    pub const fn coach(radius: f32) -> Self {
        Self { radius, width: 0.135, flange: 0.028, tyre: 0.060, hub: 0.115, centre: Centre::Wood, axle: 0.070, journal: 0.255, paint: of::FRAME }
    }

    /// Outer face of the tyre from the middle of the track.
    #[must_use]
    pub fn outer(&self) -> f32 {
        BACK_TO_BACK * 0.5 + self.width
    }

    /// Middle of the wheel centre from the middle of the track.
    #[must_use]
    pub fn mid(&self) -> f32 {
        BACK_TO_BACK * 0.5 + self.width * 0.52
    }

    /// Tyre of the left wheel: tread coned 1 in 20, flange inside. Axis along `x`.
    #[must_use]
    pub fn tyre_mesh(&self) -> Mesh {
        let (r, w, f) = (self.radius, self.width, self.flange);
        let x = BACK_TO_BACK * 0.5;
        let inner = r - self.tyre;
        let p = [
            [0.0, inner], [0.0, r + f * 0.45], [0.004, r + f * 0.82], [0.011, r + f], [0.018, r + f * 0.96], [0.025, r + f * 0.70], [0.030, r + f * 0.32], [0.036, r + 0.004], [0.044, r + 0.0010],
            [0.072, r], [w - 0.012, r - 0.0030], [w - 0.004, r - 0.006], [w, r - 0.012], [w, inner + 0.004], [w - 0.004, inner], [0.0, inner],
        ];
        turned(v(x, 0.0, 0.0), Vec3::X, &p, 128)
    }

    /// Centre of the left wheel, hub and all.
    #[must_use]
    pub fn centre_mesh(&self) -> Mesh {
        let x = self.mid();
        let inner = self.radius - self.tyre;
        let rim = 0.028f32.min(inner * 0.08);
        let hw = self.width * 0.40;
        let mut m = Mesh::default();
        // rim under the tyre
        let felloe = |deep: f32| turned(v(x, 0.0, 0.0), Vec3::X, &[[-hw, inner], [-hw, inner - rim], [-hw * 0.7, inner - rim - deep], [hw * 0.7, inner - rim - deep], [hw, inner - rim], [hw, inner], [-hw, inner]], 128).flipped();
        let hub = turned(v(x, 0.0, 0.0), Vec3::X, &[[-0.088, 0.0], [-0.088, self.hub * 0.90], [-0.078, self.hub], [0.074, self.hub], [0.086, self.hub * 0.92], [0.088, self.axle * 1.05], [0.088, 0.0]], 48);
        m.add(&hub);
        match self.centre {
            Centre::Spokes { count, wide } => {
                m.add(&felloe(0.010));
                let ring = oval(Vec2::ZERO, 1.0, 1.0, 14);
                let (a, b) = (self.hub * 0.9, inner - rim * 0.8);
                for k in 0..count {
                    let t = (k as f32 + 0.5) / count as f32 * TAU;
                    let d = v(0.0, t.cos(), t.sin());
                    let across = v(0.0, -t.sin(), t.cos());
                    // flares into hub and rim
                    let spoke = Mesh::grid(12, ring.len(), |u, w| {
                        let q = ring[(w * ring.len() as f32).round() as usize % ring.len()];
                        let taper = 1.0 - 0.30 * u;
                        let flare = 1.0 + 0.55 * (1.0 - (u / 0.12).min(1.0)).powi(2) + 0.75 * (1.0 - ((1.0 - u) / 0.10).min(1.0)).powi(2);
                        d * (a + (b - a) * u) + across * (q.x * wide * 0.5 * taper * flare) + v(x + q.y * wide * 0.36 * taper, 0.0, 0.0)
                    });
                    m.add(&spoke);
                }
            }
            Centre::Plate => {
                m.add(&felloe(0.004));
                let (a, b) = (self.hub * 0.85, inner - rim);
                let dish = |t: f32| 0.022 * (PI * t).sin() - 0.018 * (1.0 - t);
                let n = 14;
                let mut p: Vec<[f32; 2]> = (0..=n).map(|i| { let t = i as f32 / n as f32; [dish(t) - 0.011 - 0.010 * (1.0 - t), a + (b - a) * t] }).collect();
                p.extend((0..=n).rev().map(|i| { let t = i as f32 / n as f32; [dish(t) + 0.011 + 0.010 * (1.0 - t), a + (b - a) * t] }));
                m.add(&turned(v(x, 0.0, 0.0), Vec3::X, &p, 96));
            }
            Centre::Wood => {
                // the iron rings that clamp the segments, with their bolts
                for s in [-1.0f32, 1.0] {
                    let f = 0.046 * s;
                    for (a, b) in [(self.hub * 0.9, self.hub * 1.75), (inner - 0.062, inner)] {
                        let ring = turned(v(x + f, 0.0, 0.0), Vec3::X * s, &[[0.0, a], [0.0, b], [0.010, b], [0.012, b - 0.003], [0.012, a + 0.003], [0.010, a], [0.0, a]], 96);
                        m.add(&ring);
                    }
                    for (n, at) in [(8, self.hub * 1.45), (16, inner - 0.034)] {
                        for k in 0..n {
                            let t = (k as f32 + 0.5) / n as f32 * TAU;
                            m.add(&hex(v(x + f + 0.010 * s, at * t.cos(), at * t.sin()), Vec3::X * s, 0.026, 0.014));
                        }
                    }
                }
            }
        }
        m
    }

    /// Sixteen teak segments for a [`Centre::Wood`] wheel.
    fn segments(&self) -> Mesh {
        let x = self.mid();
        let (a, b) = (self.hub * 0.95, self.radius - self.tyre - 0.001);
        let mut m = Mesh::default();
        for k in 0..16 {
            let (t0, t1) = ((k as f32 + 0.012) / 16.0 * TAU, (k as f32 + 0.988) / 16.0 * TAU);
            for s in [-1.0f32, 1.0] {
                let g = Mesh::grid(1, 4, |u, w| {
                    let (r, t) = (a + (b - a) * u, t0 + (t1 - t0) * w);
                    v(x + 0.046 * s, r * t.cos(), r * t.sin())
                });
                m.add(&if s > 0.0 { g.flipped() } else { g });
            }
        }
        m
    }
}

/// Two wheels and their axle, on the current bone, with the axle through the origin.
pub fn wheelset(m: &mut Model, w: &WheelSpec) {
    m.pair("tyre", w.tyre_mesh(), of::TYRE);
    m.pair("wheel", w.centre_mesh(), w.paint);
    if w.centre == Centre::Wood {
        m.pair("wheel wood", w.segments(), Finish { tint: [0.10, 0.045, 0.02], ..of::TEAK });
    }
    let (o, a) = (w.outer(), w.axle);
    let half = [[0.0, a * 0.93], [w.mid() - 0.16, a], [w.mid() - 0.10, a * 1.12], [w.mid() + 0.09, a * 1.12], [o + 0.012, a * 0.98], [o + 0.03, a * 0.80], [o + w.journal, a * 0.78]];
    let mut p: Vec<[f32; 2]> = vec![[-o - w.journal, 0.0]];
    p.extend(half.iter().rev().map(|q| [-q[0], q[1]]));
    p.extend(&half[1..]);
    p.push([o + w.journal, 0.0]);
    m.put("axle", turned(Vec3::ZERO, Vec3::X, &p, 32), of::IRON);
}

/// Axlebox of the left side on an axle through the origin: cast body, face plate, oil lid.
/// `x` is the middle of the journal.
#[must_use]
pub fn axlebox(x: f32) -> Mesh {
    let mut m = boxed(v(x - 0.105, -0.150, -0.118), v(x + 0.095, 0.135, 0.118), 0.018);
    // cheeks that slide in the horns
    for s in [-1.0f32, 1.0] {
        m.add(&boxed(v(x - 0.085, -0.115, s * 0.118 - 0.016), v(x - 0.055, 0.125, s * 0.118 + 0.016), 0.004));
        m.add(&boxed(v(x + 0.030, -0.115, s * 0.118 - 0.016), v(x + 0.058, 0.125, s * 0.118 + 0.016), 0.004));
    }
    // face, bulged, with four bolts and a hinged lid
    let face = Mesh::grid(10, 28, |u, w| {
        let t = w * TAU;
        let (r, k) = (u * 0.100, (1.0 - u * u).max(0.0).sqrt());
        v(x + 0.093 + 0.034 * k, -0.012 + r * t.sin() * 1.05, r * t.cos())
    });
    m.add(&face);
    for (a, b) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        m.add(&hex(v(x + 0.093, a * 0.105 - 0.008, b * 0.092), Vec3::X, 0.030, 0.018));
    }
    m.add(&boxed(v(x + 0.080, 0.062, -0.060), v(x + 0.122, 0.112, 0.060), 0.008));
    m.add(&rod(v(x + 0.108, 0.115, -0.066), v(x + 0.108, 0.115, 0.066), 0.009));
    // spring seat
    m.add(&boxed(v(x - 0.055, 0.130, -0.075), v(x + 0.055, 0.165, 0.075), 0.006));
    m
}

/// Leaf spring along `z`, hung at its ends, its buckle under the middle at `y = 0`. The leaves
/// lie above the buckle's foot; `rise` is how much the ends stand above the middle.
#[must_use]
pub fn leaf_spring(half: f32, leaves: u32, wide: f32, thick: f32, rise: f32) -> Mesh {
    let mut m = Mesh::default();
    for k in 0..leaves {
        // the longest leaf on top
        let l = half * (1.0 - 0.86 * k as f32 / leaves as f32);
        let y0 = 0.020 + thick * (leaves - 1 - k) as f32;
        let at = |z: f32| y0 + thick * 0.5 + rise * (z / half).powi(2);
        let n = 16;
        let line: Vec<Vec3> = (0..=n).map(|i| { let z = l * (2.0 * i as f32 / n as f32 - 1.0); v(0.0, at(z), z) }).collect();
        let (a, b) = (wide * 0.5, thick * 0.47);
        m.add(&Mesh::sweep(&line, &[Vec2::new(-a, -b), Vec2::new(a, -b), Vec2::new(a, b * 0.3), Vec2::new(a * 0.94, b), Vec2::new(-a * 0.94, b), Vec2::new(-a, b * 0.3)], true, false, |_| Vec3::Y, |_| 1.0));
    }
    let high = 0.020 + thick * leaves as f32;
    m.add(&boxed(v(-wide * 0.5 - 0.016, 0.0, -0.050), v(wide * 0.5 + 0.016, high + 0.022, 0.050), 0.006));
    for s in [-1.0f32, 1.0] {
        let y = 0.020 + thick * leaves as f32 - thick * 0.5 + rise;
        m.add(&rod(v(-wide * 0.62, y, s * half), v(wide * 0.62, y, s * half), thick * 1.35));
    }
    m
}

/// Coil spring standing on the origin.
#[must_use]
pub fn coil_spring(high: f32, r: f32, wire: f32, turns: f32) -> Mesh {
    let n = (turns * 22.0) as usize;
    let line: Vec<Vec3> = (0..=n).map(|i| {
        let t = i as f32 / n as f32;
        let (s, c) = (t * turns * TAU).sin_cos();
        // closed at both ends
        let e = ease(0.0, 0.12, t) * 0.5 + ease(0.88, 1.0, t) * 0.5;
        v(c * r, wire + (high - 2.0 * wire) * (0.06 * e * 2.0 + 0.88 * t).min(1.0), s * r)
    }).collect();
    let ring: Vec<Vec2> = oval(Vec2::ZERO, wire, wire, 10);
    Mesh::sweep(&line, &ring, true, false, |_| Vec3::Y, |_| 1.0)
}

/// Cast brake block on a wheel of this radius whose axle is the origin, pressing from `side` (+1
/// ahead, -1 behind), with its hanger up to `top`. `x` is the middle of the tread.
#[must_use]
pub fn brake_block(radius: f32, x: f32, side: f32, top: f32) -> Mesh {
    let gap = 0.006;
    let mut m = Mesh::default();
    let (r0, r1) = (radius + gap, radius + gap + 0.050);
    let n = 14;
    let at = |r: f32, t: f32| { let a = (t - 0.5) * 0.62 - 0.05; v(0.0, r * a.sin(), side * r * a.cos()) };
    let mut ring: Vec<Vec2> = vec![];
    ring.extend((0..=n).map(|i| { let p = at(r0, i as f32 / n as f32); Vec2::new(p.z, p.y) }));
    ring.extend((0..=n).rev().map(|i| { let p = at(r1, i as f32 / n as f32); Vec2::new(p.z, p.y) }));
    m.add(&plate_x(&ring, &[], x - 0.042, x + 0.042, 0.003));
    let grip = at(r1 + 0.020, 0.5);
    m.add(&boxed(v(x - 0.022, grip.y - 0.07, grip.z - 0.035), v(x + 0.022, grip.y + 0.07, grip.z + 0.030), 0.006));
    for s in [-1.0f32, 1.0] {
        let a = Vec2::new(grip.z, grip.y);
        let b = Vec2::new(grip.z + side * 0.03, top);
        m.add(&plate_x(&link(a, 0.030, b, 0.030, 0.016), &[], x + s * 0.034 - 0.006, x + s * 0.034 + 0.006, 0.0));
    }
    m.add(&rod(v(x - 0.055, grip.y, grip.z), v(x + 0.055, grip.y, grip.z), 0.014));
    m.add(&rod(v(x - 0.055, top, grip.z + side * 0.03), v(x + 0.055, top, grip.z + side * 0.03), 0.014));
    m
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BogieSpec {
    pub wheelbase: f32,
    pub wheel: WheelSpec,
    /// Middle of the side frames from the middle of the track.
    pub frame_x: f32,
    /// Top of the side frames.
    pub frame_top: f32,
    /// Where the car body rests.
    pub seat: f32,
    /// How far the side frames reach past the axles.
    pub overhang: f32,
    pub paint: Finish,
    pub brakes: bool,
}

impl BogieSpec {
    /// Under the sleeping and dining cars of the 1890s: riveted plate frame, leaf springs over
    /// the boxes hung on coils, the body on elliptic springs across the middle.
    #[must_use]
    pub const fn grand_express() -> Self {
        Self { wheelbase: 2.50, wheel: WheelSpec::coach(0.485), frame_x: 0.895, frame_top: 0.86, seat: 0.99, overhang: 0.52, paint: of::FRAME, brakes: true }
    }

    /// The whole bogie; see the module for its bones.
    #[must_use]
    pub fn build(&self) -> Model {
        let mut m = Model::default();
        let (hb, r, fx, top) = (self.wheelbase * 0.5, self.wheel.radius, self.frame_x, self.frame_top);
        // the boxes and springs ride outside the frame
        let jx = fx + 0.085;
        // side frame: one plate, deep in the middle, horns round the boxes
        let end = hb + self.overhang;
        let spring = self.overhang - 0.02;
        let horn = 0.145;
        let mut o: Vec<Vec2> = vec![];
        let half = [
            [0.0, top - 0.42], [hb - horn - 0.42, top - 0.42], [hb - horn - 0.16, r - 0.15], [hb - horn - 0.10, r - 0.24], [hb - horn, r - 0.24], [hb - horn, top - 0.20],
            [hb + horn, top - 0.20], [hb + horn, r - 0.24], [hb + horn + 0.10, r - 0.24], [hb + horn + 0.15, r - 0.10], [end - 0.10, top - 0.26], [end, top - 0.20], [end, top],
        ];
        o.extend(half.iter().map(|p| Vec2::new(p[0], p[1])));
        o.extend(half.iter().rev().map(|p| Vec2::new(-p[0], p[1])));
        let o = filleted(&o, 0.045);
        let windows = [rect(Vec2::new(-0.30, top - 0.33), Vec2::new(0.30, top - 0.13), 0.06)];
        m.pair("bogie frame", plate_x(&o, &windows, fx - 0.008, fx + 0.008, 0.0), self.paint);
        // angle irons along the top, gussets, rivets
        let mut angle = boxed(v(fx - 0.075, top - 0.012, -end), v(fx + 0.012, top + 0.002, end), 0.003);
        angle.add(&boxed(v(fx + 0.008, top - 0.080, -end), v(fx + 0.020, top + 0.002, end), 0.003));
        m.pair("bogie angle", angle, self.paint);
        let mut spots = vec![];
        for p in along(v(fx + 0.020, top - 0.045, -end + 0.05), v(fx + 0.020, top - 0.045, end - 0.05), 0.105) {
            spots.push(p);
        }
        for s in [-1.0f32, 1.0] {
            for e in [-1.0f32, 1.0] {
                // cast horn guides with their rivets
                let z = s * hb + e * (horn - 0.012);
                m.pair("horn guide", boxed(v(fx - 0.045, r - 0.235, z - 0.013), v(fx + 0.045, top - 0.205, z + 0.013), 0.004).with(&boxed(v(fx + 0.006, r - 0.235, z - 0.013 + e * 0.02 - 0.03), v(fx + 0.020, top - 0.17, z + 0.013 + e * 0.02 + 0.03), 0.004)), self.paint);
                spots.extend(along(v(fx + 0.020, r - 0.20, z + e * 0.035), v(fx + 0.020, top - 0.20, z + e * 0.035), 0.075));
            }
            // keep plate across the foot of the horns
            m.pair("horn keep", boxed(v(fx - 0.022, r - 0.262, s * hb - horn - 0.09), v(fx + 0.022, r - 0.236, s * hb + horn + 0.09), 0.004), self.paint);
            // headstocks
            m.put("bogie headstock", boxed(v(-fx, top - 0.20, s * end - 0.010), v(fx, top, s * end + 0.010), 0.004).with(&boxed(v(-fx, top - 0.014, s * (end - 0.045) - 0.045), v(fx, top, s * (end - 0.045) + 0.045), 0.004)), self.paint);
            // transoms either side of the bolster
            m.put("transom", boxed(v(-fx, top - 0.32, s * 0.33 - 0.010), v(fx, top - 0.02, s * 0.33 + 0.010), 0.004).with(&boxed(v(-fx, top - 0.034, s * 0.37 - 0.045), v(fx, top - 0.02, s * 0.37 + 0.045), 0.004)), self.paint);
            // boxes and their springs, which hang from brackets on the frame by coils
            let z = s * hb;
            m.pair("axlebox", axlebox(jx - 0.01).moved(v(0.0, r, z)), of::FRAME);
            let sy = r + 0.165;
            m.pair("axle spring", leaf_spring(spring, 8, 0.090, 0.0115, 0.075).moved(v(jx, sy, z)), self.paint);
            for e in [-1.0f32, 1.0] {
                let (hz, hy) = (z + e * spring, sy + 0.020 + 0.0115 * 7.5 + 0.075);
                let mut hang = rod(v(jx, hy + 0.03, hz), v(jx, hy - 0.265, hz), 0.012);
                hang.add(&turned(v(jx, hy - 0.265, hz), Vec3::Y, &[[0.0, 0.0], [0.0, 0.052], [0.014, 0.052], [0.018, 0.0]], 20));
                hang.add(&hex(v(jx, hy - 0.285, hz), Vec3::Y, 0.036, 0.022));
                hang.add(&boxed(v(fx, hy - 0.125, hz - 0.035), v(jx + 0.045, hy - 0.100, hz + 0.035), 0.004));
                hang.add(&boxed(v(fx, hy - 0.22, hz - 0.008), v(jx - 0.03, hy - 0.100, hz + 0.008), 0.003));
                m.pair("spring hanger", hang, self.paint);
                m.pair("hanger coil", coil_spring(0.120, 0.036, 0.0085, 4.5).moved(v(jx, hy - 0.247, hz)), self.paint);
            }
        }
        m.many("rivet", rivet(0.0125), self.paint, spots.iter().flat_map(|p| [onto(*p, Vec3::X), onto(v(-p.x, p.y, p.z), Vec3::NEG_X)]));
        // swinging plank, elliptic springs, bolster with its centre plate and side rubbers
        let plank = top - 0.50;
        m.put("spring plank", boxed(v(-fx + 0.05, plank - 0.03, -0.20), v(fx - 0.05, plank, 0.20), 0.004), self.paint);
        for z in [-0.105f32, 0.105] {
            for x in [-0.62f32, 0.62] {
                let nest = |up: bool| {
                    let s = leaf_spring(0.30, 5, 0.085, 0.0105, 0.052);
                    // the springs lie across the track
                    let s = s.map(|p| v(p.z, p.y, -p.x));
                    if up { s } else { s.map(|p| v(p.x, -p.y, p.z)).flipped() }
                };
                m.put("elliptic spring", nest(true).moved(v(x, plank, z)), self.paint);
                m.put("elliptic spring", nest(false).moved(v(x, plank + 0.268, z)), self.paint);
            }
        }
        let b = plank + 0.268;
        m.put("bolster", boxed(v(-fx - 0.02, b, -0.19), v(fx + 0.02, self.seat - 0.06, 0.19), 0.012), self.paint);
        m.put("centre plate", turned(v(0.0, self.seat - 0.065, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.21], [0.045, 0.20], [0.065, 0.15], [0.065, 0.0]], 40), of::IRON);
        m.pair("side bearer", boxed(v(0.74, self.seat - 0.065, -0.07), v(0.88, self.seat, 0.07), 0.01), of::IRON);
        for s in [-1.0f32, 1.0] {
            m.pair("swing link", rod(v(fx - 0.10, plank - 0.02, s * 0.235), v(fx - 0.07, top - 0.05, s * 0.285), 0.017), self.paint);
        }
        if self.brakes {
            let x = self.wheel.outer() - 0.062;
            for s in [-1.0f32, 1.0] {
                for side in [-1.0f32, 1.0] {
                    m.pair("brake block", brake_block(r, x, side, top - r - 0.03).moved(v(0.0, r, s * hb)), of::RUSTY);
                }
                // beam between the blocks and the pull rod down the middle
                for side in [-1.0f32, 1.0] {
                    let z = s * hb + side * (r + 0.082);
                    m.put("brake beam", boxed(v(-x, r - 0.052, z - 0.012), v(x, r - 0.012, z + 0.012), 0.004), self.paint);
                }
            }
            m.put("brake rod", rod(v(0.12, r - 0.03, -hb - r - 0.08), v(0.12, r - 0.03, hb + r + 0.08), 0.014), self.paint);
        }
        for k in 0..2 {
            m.new_bone(&format!("axle {k}"));
            wheelset(&mut m, &self.wheel);
        }
        m.bone = 0;
        m
    }

    /// Where the bones stand when the wheels have rolled `rolled` metres; body first.
    #[must_use]
    pub fn pose(&self, rolled: f32) -> Vec<Affine3A> {
        let turn = Affine3A::from_rotation_x(rolled / self.wheel.radius);
        let hb = self.wheelbase * 0.5;
        vec![Affine3A::IDENTITY, shift(0.0, self.wheel.radius, hb) * turn, shift(0.0, self.wheel.radius, -hb) * turn]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheels_run_on_the_rails() {
        let w = WheelSpec::coach(0.485);
        let t = w.tyre_mesh();
        // tread meets the rail head near its middle
        let rail = crate::track::TrackSpec::express().rail_x();
        let r = t.points.iter().filter(|p| (p.x - rail).abs() < 0.02).map(|p| p.y.hypot(p.z)).fold(0.0f32, f32::max);
        assert!((r - w.radius).abs() < 0.003, "{r}");
        // flanges clear the inner faces of the heads by a few millimetres
        let play = 1.435 * 0.5 - (BACK_TO_BACK * 0.5 + 0.030);
        assert!(play > 0.003 && play < 0.012, "{play}");
    }

    #[test]
    fn a_bogie_stays_off_the_rails_and_has_two_axles() {
        let b = BogieSpec::grand_express();
        let m = b.build();
        assert_eq!(m.bones.len(), 3);
        assert_eq!(b.pose(1.0).len(), 3);
        for p in m.placed.iter().filter(|p| p.bone == 0) {
            let s = &m.shapes[p.shape as usize];
            let low = s.mesh.points.iter().map(|q| p.at.transform_point3(*q).y).fold(f32::MAX, f32::min);
            assert!(low > 0.09, "{} hangs to {low}", s.name);
        }
        assert_eq!(m.faults(), Vec::<String>::new());
    }
}
