// SPDX-License-Identifier: MPL-2.0
//! London: the Elizabeth Tower, the clock tower of the Palace of Westminster
//! (`foreplay-polyamour::city_london`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes (English Wikipedia, "Big Ben"): 96 m high on a square base of 12 m a side; dial
//! centres 54.9 m above the ground; dials 6.9 m across, of cast iron tracery holding opal glass,
//! in gilded square surrounds; brick clad in sand-coloured Anston limestone; a spire covered in
//! cast-iron tiles, with the Ayrton Light over the belfry; Perpendicular Gothic by Barry and
//! Pugin. The heights of the stages, the width of the panels and the profile of the spire are
//! estimated from photographs. The tower faces along +Z; Y = 0 is the ground.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_openings::{OpeningHead, opening_outline};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{frame_ring, join, lathe, plate, soft_box, tube};
use crate::city_street::{v2, v3};
use crate::classical::{ClassicalError, check_size};
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, ashlar};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockTowerSpec {
    /// Side of the shaft.
    pub side: f64,
    pub height: f64,
    /// Height of the dial centres and diameter of the dials.
    pub dial_centre: f64,
    pub dial: f64,
    /// Time shown, hours and minutes.
    pub time: (u32, u32),
    pub stuff: Stuff,
}

impl Default for ClockTowerSpec {
    fn default() -> Self {
        Self {
            side: 12.0,
            height: 96.0,
            dial_centre: 54.9,
            dial: 6.9,
            time: (10, 8),
            stuff: Stuff::Limestone,
        }
    }
}

/// Heights of the stages that follow from the spec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockTowerPlan {
    pub plinth: f64,
    /// Bottom and top of the clock stage.
    pub clock: [f64; 2],
    /// Top of the belfry.
    pub belfry: f64,
    /// Foot of the iron spire, and its tip below the finial.
    pub spire: [f64; 2],
}

impl ClockTowerSpec {
    pub fn plan(&self) -> ClockTowerPlan {
        let k = self.height / 96.0;
        let r = self.dial * 0.5;
        ClockTowerPlan {
            plinth: 2.6 * k,
            clock: [
                self.dial_centre - r - 2.9 * k,
                self.dial_centre + r + 3.4 * k,
            ],
            belfry: self.dial_centre + r + 3.4 * k + 10.5 * k,
            spire: [
                self.dial_centre + r + 3.4 * k + 14.0 * k,
                self.height - 3.2 * k,
            ],
        }
    }
}

/// The four faces of a square of half side `h`, front first, turning to the right.
fn sides(h: f64) -> [(Face, DMat3); 4] {
    [0, 1, 2, 3].map(|i| {
        let yaw = f64::from(i) * FRAC_PI_2;
        let turn = DMat3::from_rotation_y(yaw);
        (
            Face::Flat {
                origin: turn * v3(0.0, 0.0, h),
                out: turn * DVec3::Z,
            },
            turn,
        )
    })
}

/// Pinnacle of `r` radius and `h` high: an octagonal shaft with a little gable band and a
/// crocketed spirelet, standing on its foot at the origin.
fn pinnacle(r: f64, h: f64) -> PieceMesh {
    let shaft = h * 0.45;
    let mut m = lathe(
        &[
            v2(r * 1.15, 0.0),
            v2(r * 1.15, r * 0.4),
            v2(r, r * 0.55),
            v2(r, shaft),
            v2(r * 1.2, shaft + r * 0.3),
            v2(r * 1.2, shaft + r * 0.6),
        ],
        DVec3::ZERO,
        8,
    );
    let spire: Vec<DVec2> = (0..=10)
        .map(|i| {
            let t = f64::from(i) / 10.0;
            v2(
                r * 1.0 * (1.0 - t).powf(1.3) + 0.002,
                shaft + r * 0.6 + (h - shaft - r * 0.6) * t,
            )
        })
        .collect();
    join(&mut m, &lathe(&spire, DVec3::ZERO, 8));
    // crockets: small knobs up the eight edges
    for i in 1..5 {
        let t = f64::from(i) / 5.0;
        let y = shaft + r * 0.6 + (h - shaft - r * 0.6) * t;
        let rr = r * (1.0 - t).powf(1.3) + r * 0.12;
        for j in 0..8 {
            let a = TAU * f64::from(j) / 8.0;
            let c = v3(a.cos() * rr, y, a.sin() * rr);
            join(
                &mut m,
                &soft_box(
                    c - DVec3::splat(r * 0.09),
                    c + DVec3::splat(r * 0.09),
                    r * 0.04,
                ),
            );
        }
    }
    m
}

/// Blind Perpendicular panel: a moulded frame with a pointed, cusped head, `w` by `h`, standing
/// out of the wall face by `d`.
fn tracery_panel(w: f64, h: f64, d: f64) -> PieceMesh {
    let o = opening_outline(0.0, 0.0, w, h, OpeningHead::Pointed { rise: 0.55 }, 16);
    let mut m = frame_ring(&o, 0.075, -0.02, d, 0.03);
    // a cusp pair under the point
    let y = h - w * 0.62;
    join(
        &mut m,
        &soft_box(
            v3(-w * 0.5 + 0.06, y, -0.02),
            v3(w * 0.5 - 0.06, y + 0.05, d * 0.8),
            0.01,
        ),
    );
    m
}

/// The clock face: a ring of iron tracery with opal glass, gilt numerals, a gilded square
/// surround. Built for a dial of radius `r` centred at the origin, facing +Z.
fn dial(m: &mut BuildingModel, at: DVec3, turn: DMat3, r: f64, time: (u32, u32), stone: Stuff) {
    let b = m.bears;
    m.bears = false;
    let put = |m: &mut BuildingModel, mesh: PieceMesh, s: Stuff| {
        let id = m.shape(mesh, s);
        m.place(id, at, turn, DVec3::ONE);
    };
    // opal glass, one disc behind the tracery (white, so drawn as marble until there is an opal stuff)
    let disc: Vec<DVec2> = (0..48)
        .map(|i| {
            let a = TAU * f64::from(i) / 48.0;
            v2(a.cos(), a.sin()) * r
        })
        .collect();
    put(m, plate(&disc, -0.12, -0.10, 0.0), Stuff::Marble);
    // iron rings and radial bars, the tracery of the dial
    let mut iron = PieceMesh::default();
    for rr in [r, r * 0.86, r * 0.62, r * 0.4, r * 0.18] {
        let ring: Vec<DVec3> = (0..=64)
            .map(|i| {
                let a = TAU * f64::from(i) / 64.0;
                v3(a.cos() * rr, a.sin() * rr, -0.06)
            })
            .collect();
        join(
            &mut iron,
            &tube(&ring, if rr == r { 0.09 } else { 0.035 }, 6),
        );
    }
    for i in 0..60 {
        let a = TAU * f64::from(i) / 60.0;
        let (c, s) = (a.cos(), a.sin());
        let inner = if i % 5 == 0 { r * 0.18 } else { r * 0.86 };
        join(
            &mut iron,
            &tube(
                &[v3(c * inner, s * inner, -0.07), v3(c * r, s * r, -0.07)],
                if i % 5 == 0 { 0.03 } else { 0.012 },
                4,
            ),
        );
    }
    put(m, iron, Stuff::CastIron);
    // gilt numerals as bars in the band between the outer rings
    let mut gilt = PieceMesh::default();
    for i in 0..12 {
        let a = FRAC_PI_2 - TAU * i as f64 / 12.0;
        let (c, s) = (a.cos(), a.sin());
        let n = if i == 0 {
            3
        } else {
            [2, 1, 2, 3, 2, 1, 2, 3, 2, 1, 2][i - 1].min(3)
        };
        let side = v3(-s, c, 0.0);
        for k in 0..n {
            let off = (f64::from(k) - f64::from(n - 1) * 0.5) * 0.11;
            let p = v3(c, s, 0.0) * r * 0.9 + side * off;
            let q = v3(c, s, 0.0) * r * 0.97 + side * off;
            join(
                &mut gilt,
                &tube(&[p + DVec3::Z * -0.03, q + DVec3::Z * -0.03], 0.028, 4),
            );
        }
    }
    // the hands: hour and minute, gun metal and copper
    let (hh, mm) = time;
    let ma = FRAC_PI_2 - TAU * f64::from(mm) / 60.0;
    let ha = FRAC_PI_2 - TAU * (f64::from(hh % 12) + f64::from(mm) / 60.0) / 12.0;
    let hand = |a: f64, len: f64, w: f64, z: f64| {
        let (c, s) = (a.cos(), a.sin());
        let d = v2(c, s);
        let n = v2(-s, c);
        let o = [
            -d * len * 0.2 - n * w * 0.4,
            d * len * 0.75 - n * w,
            d * len,
            d * len * 0.75 + n * w,
            -d * len * 0.2 + n * w * 0.4,
        ];
        plate(&o, z, z + 0.04, 0.005)
    };
    put(m, hand(ma, r * 0.93, 0.13, 0.02), Stuff::Verdigris);
    put(m, hand(ha, r * 0.62, 0.2, 0.07), Stuff::Bronze);
    join(
        &mut gilt,
        &lathe(
            &[v2(0.25, 0.0), v2(0.25, 0.08), v2(0.1, 0.2), v2(0.0, 0.22)],
            DVec3::ZERO,
            12,
        )
        .rotated_x(),
    );
    put(m, gilt, Stuff::Gilt);
    // the gilded square surround with its spandrels
    let s = r + 0.75;
    let mut sq = PieceMesh::default();
    let ring: Vec<DVec2> = vec![v2(-s, -s), v2(s, -s), v2(s, s), v2(-s, s)];
    join(&mut sq, &frame_ring(&ring, 0.35, -0.05, 0.22, 0.08));
    put(m, sq, stone);
    let mut sp = PieceMesh::default();
    let q = s - 0.35;
    for (sx, sy) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        // corner of the square, down its edges to the middles, back round the dial
        let mut o = vec![v2(sx * q, 0.0), v2(sx * q, sy * q), v2(0.0, sy * q)];
        let (a0, a1) = (sy.atan2(0.0), 0.0f64.atan2(sx));
        let span = {
            let mut d = a1 - a0;
            while d > PI {
                d -= TAU;
            }
            while d < -PI {
                d += TAU;
            }
            d
        };
        for i in 0..=10 {
            let a = a0 + span * f64::from(i) / 10.0;
            o.push(v2(a.cos(), a.sin()) * (r + 0.1));
        }
        let area: f64 = o
            .iter()
            .zip(o.iter().cycle().skip(1))
            .map(|(a, b)| a.x * b.y - b.x * a.y)
            .sum();
        if area < 0.0 {
            o.reverse();
        }
        join(&mut sp, &plate(&o, -0.08, 0.0, 0.005));
    }
    put(m, sp, Stuff::Gilt);
    m.bears = b;
}

trait Turn {
    fn rotated_x(self) -> Self;
}
impl Turn for PieceMesh {
    /// Turns a lathe about +Y into one about +Z.
    fn rotated_x(mut self) -> Self {
        for v in &mut self.vertices {
            v.pos = [v.pos[0], -v.pos[2], v.pos[1]];
            v.normal = [v.normal[0], -v.normal[2], v.normal[1]];
        }
        self
    }
}

/// Builds the Elizabeth Tower.
pub fn elizabeth_tower(s: &ClockTowerSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("side", s.side, 6.0, 24.0)?;
    check_size("height", s.height, s.side * 5.0, s.side * 12.0)?;
    check_size("dial", s.dial, s.side * 0.3, s.side * 0.7)?;
    check_size("dial_centre", s.dial_centre, s.height * 0.4, s.height * 0.7)?;
    let p = s.plan();
    let k = s.height / 96.0;
    let st = s.stuff;
    let h = s.side * 0.5;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();

    // ---- plinth ----
    let ps = AshlarSpec {
        thick: 1.2,
        course: 0.52,
        length: 1.3,
        edge: 0.03,
        stuff: Stuff::Granite,
    };
    for (i, (f, _)) in sides(h + 0.35).into_iter().enumerate() {
        let e = if i % 2 == 0 { h + 0.35 } else { h + 0.35 - 1.2 };
        ashlar(&mut m, &mut b, &f, [-e, e], [-0.6, p.plinth], &[], &ps);
    }

    // ---- shaft: walls with slit windows, covered in tiers of blind tracery ----
    let tiers = ((p.clock[0] - p.plinth) / (5.8 * k)).round().max(2.0) as usize;
    let tier = (p.clock[0] - p.plinth) / tiers as f64;
    let cols = ((s.side - 1.6 * k) / (1.15 * k)).round().max(3.0) as usize;
    let pw = (s.side - 1.6 * k) / cols as f64;
    let ws = AshlarSpec {
        thick: 1.4,
        course: 0.48,
        length: 1.2,
        edge: 0.008,
        stuff: st,
    };
    let panel = m.shape(tracery_panel(pw, tier - 0.65, 0.09), st);
    let slit = m.shape(
        soft_box(v3(-0.16, 0.0, -0.4), v3(0.16, 1.6, -0.25), 0.002),
        Stuff::Glass,
    );
    for (i, (f, turn)) in sides(h).into_iter().enumerate() {
        let e = if i % 2 == 0 { h } else { h - ws.thick };
        let mut holes = Vec::new();
        for t in 0..tiers {
            let y = p.plinth + tier * t as f64 + 1.2;
            holes.push(Hole {
                u: [-0.18, 0.18],
                y: [y, y + 1.65],
            });
        }
        if i % 2 == 0 {
            ashlar(
                &mut m,
                &mut b,
                &f,
                [-e, e],
                [p.plinth, p.clock[0]],
                &holes,
                &ws,
            );
        } else {
            ashlar(
                &mut m,
                &mut b,
                &f,
                [-e, e],
                [p.plinth, p.clock[0]],
                &[],
                &ws,
            );
        }
        let bb = m.bears;
        m.bears = false;
        for t in 0..tiers {
            let y = p.plinth + tier * t as f64;
            for c in 0..cols {
                let u = -h + 0.8 * k + pw * (c as f64 + 0.5);
                f.put(&mut m, panel, u, y + 0.3, 0.0);
            }
            if i % 2 == 0 {
                m.place(
                    slit,
                    turn * v3(0.0, y + 1.2, h) + v3(0.0, 0.0, 0.0),
                    turn,
                    DVec3::ONE,
                );
            }
            // string course over each tier
            let course = soft_box(v3(-h - 0.05, 0.0, -0.05), v3(h + 0.05, 0.22, 0.16), 0.02);
            let cid = m.shape(course, st);
            m.place(cid, turn * v3(0.0, y + tier - 0.3, h), turn, DVec3::ONE);
        }
        m.bears = bb;
        // corner buttress strips up the whole shaft
        let corner = turn * v3(h, 0.0, h);
        m.block(
            corner + v3(-0.45, p.plinth, -0.45),
            corner + v3(0.25, p.clock[0], 0.25),
            0.02,
            st,
        );
    }

    // ---- clock stage: projecting, a dial on each face ----
    let hc = h + 0.35 * k;
    let cs = AshlarSpec {
        thick: 1.1,
        course: 0.5,
        length: 1.3,
        edge: 0.008,
        stuff: st,
    };
    for (i, (f, turn)) in sides(hc).into_iter().enumerate() {
        let e = if i % 2 == 0 { hc } else { hc - cs.thick };
        let r = s.dial * 0.5;
        let hole = if i % 2 == 0 {
            vec![Hole {
                u: [-r - 0.4, r + 0.4],
                y: [s.dial_centre - r - 0.4, s.dial_centre + r + 0.4],
            }]
        } else {
            vec![]
        };
        ashlar(
            &mut m,
            &mut b,
            &f,
            [-e, e],
            [p.clock[0], p.clock[1]],
            &hole,
            &cs,
        );
        if i % 2 == 1 {
            // the odd faces carry a dial too: fill behind it with a plain stone disc
            m.bears = false;
            let disc: Vec<DVec2> = (0..32)
                .map(|j| {
                    let a = TAU * f64::from(j) / 32.0;
                    v2(a.cos(), a.sin()) * (r + 0.3)
                })
                .collect();
            let id = m.shape(plate(&disc, -0.2, 0.06, 0.0), Stuff::Dark);
            m.place(id, turn * v3(0.0, s.dial_centre, hc), turn, DVec3::ONE);
            m.bears = true;
        }
        dial(
            &mut m,
            turn * v3(0.0, s.dial_centre, hc + 0.25),
            turn,
            r,
            s.time,
            st,
        );
        // inscription band under the dial
        let band = m.shape(
            soft_box(v3(-r - 0.6, 0.0, 0.0), v3(r + 0.6, 0.35, 0.05), 0.01),
            Stuff::Gilt,
        );
        m.bears = false;
        m.place(
            band,
            turn * v3(0.0, s.dial_centre - r - 1.6, hc),
            turn,
            DVec3::ONE,
        );
        m.bears = true;
        // a gable with a pointed panel over the dial, between two corner pinnacles
        let gable = [v2(-r - 0.8, 0.0), v2(r + 0.8, 0.0), v2(0.0, 2.6 * k)];
        let gid = m.shape(plate(&gable, -0.4, 0.25, 0.02), st);
        m.place(gid, turn * v3(0.0, p.clock[1], hc), turn, DVec3::ONE);
    }
    // cornice and pierced parapet over the clock stage
    m.block(
        v3(-hc - 0.35, p.clock[1] - 0.4, -hc - 0.35),
        v3(hc + 0.35, p.clock[1], hc + 0.35),
        0.03,
        st,
    );
    let pin = m.shape(pinnacle(0.55 * k, 6.5 * k), st);
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        m.stand(pin, v3(sx * (hc - 0.1), p.clock[1], sz * (hc - 0.1)), 0.0);
    }

    // ---- belfry: open pointed arches, three to a side ----
    let hb = h - 0.4 * k;
    let y0 = p.clock[1];
    let bs = AshlarSpec {
        thick: 0.9,
        course: 0.5,
        length: 1.1,
        edge: 0.008,
        stuff: st,
    };
    let arch_w = (2.0 * hb - 1.6 * k) / 3.0 - 0.6 * k;
    for (i, (f, turn)) in sides(hb).into_iter().enumerate() {
        let e = if i % 2 == 0 { hb } else { hb - bs.thick };
        let holes: Vec<Hole> = (0..3)
            .map(|j| {
                let u = -hb + 0.8 * k + (arch_w + 0.6 * k) * (j as f64 + 0.5) + 0.3 * k * 0.0;
                Hole {
                    u: [u - arch_w * 0.5, u + arch_w * 0.5],
                    y: [y0 + 1.4, p.belfry - 1.8],
                }
            })
            .collect();
        ashlar(
            &mut m,
            &mut b,
            &f,
            [-e, e],
            [y0, p.belfry],
            if i % 2 == 0 { &holes } else { &[] },
            &bs,
        );
        let bb = m.bears;
        m.bears = false;
        for j in 0..3 {
            let u = -hb + 0.8 * k + (arch_w + 0.6 * k) * (j as f64 + 0.5);
            let o = opening_outline(
                0.0,
                0.0,
                arch_w,
                p.belfry - 1.8 - y0 - 1.4 + 0.6,
                OpeningHead::Pointed { rise: 0.6 },
                16,
            );
            let fr = m.shape(frame_ring(&o, 0.2, -0.3, 0.12, 0.06), st);
            f.put(&mut m, fr, u, y0 + 1.4, 0.0);
            // louvres in the opening
            let n = 9;
            for l in 0..n {
                let y = y0 + 1.5 + (p.belfry - 2.0 - y0 - 1.5) * f64::from(l) / f64::from(n);
                let lv = m.shape(
                    soft_box(
                        v3(-arch_w * 0.5, 0.0, -0.5),
                        v3(arch_w * 0.5, 0.03, -0.25),
                        0.003,
                    ),
                    Stuff::Lead,
                );
                let (pt, _) = f.at(u, y, 0.0);
                m.place(lv, pt, turn * DMat3::from_rotation_x(0.5), DVec3::ONE);
            }
        }
        m.bears = bb;
    }
    m.block(
        v3(-hb - 0.3, p.belfry - 0.35, -hb - 0.3),
        v3(hb + 0.3, p.belfry, hb + 0.3),
        0.03,
        st,
    );
    let pin2 = m.shape(pinnacle(0.4 * k, 5.0 * k), st);
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        m.stand(pin2, v3(sx * hb, p.belfry, sz * hb), 0.0);
    }

    // ---- the iron spire: a gabled stage with the Ayrton Light, a steep tiled roof, the finial ----
    let ys = p.belfry;
    let hs = hb - 0.6 * k;
    // the stage under the roof: iron gables with lancet lights on each side
    for (_, turn) in sides(hs) {
        let gable = [
            v2(-hs, 0.0),
            v2(hs, 0.0),
            v2(hs, 2.2 * k),
            v2(0.0, 5.4 * k),
            v2(-hs, 2.2 * k),
        ];
        let g = m.shape(plate(&gable, -0.25, 0.0, 0.02), Stuff::CastIron);
        m.place(g, turn * v3(0.0, ys, hs), turn, DVec3::ONE);
        let bb = m.bears;
        m.bears = false;
        for j in 0..4 {
            let u = -hs * 0.6 + hs * 1.2 * f64::from(j) / 3.0;
            let o = opening_outline(
                0.0,
                0.0,
                0.7 * k,
                2.6 * k,
                OpeningHead::Pointed { rise: 0.6 },
                12,
            );
            let w = m.shape(plate(&o, 0.0, 0.04, 0.005), Stuff::Glass);
            m.place(w, turn * v3(u, ys + 0.6 * k, hs), turn, DVec3::ONE);
            let fr = m.shape(frame_ring(&o, 0.1, 0.0, 0.1, 0.03), Stuff::Gilt);
            m.place(fr, turn * v3(u, ys + 0.6 * k, hs), turn, DVec3::ONE);
        }
        m.bears = bb;
    }
    // steep pyramid of iron tiles, curved a little inwards
    let (yr0, yr1) = (p.spire[0], p.spire[1]);
    let half = |y: f64| {
        let t = ((y - yr0) / (yr1 - yr0)).clamp(0.0, 1.0);
        hs * (1.0 - t).powf(1.18) + 0.15 * k
    };
    let tile = (0.42 * k, 0.55 * k);
    let rows = ((yr1 - yr0) / (tile.1 * 0.8)).ceil() as usize;
    let bb = m.bears;
    m.bears = false;
    for r in 0..rows {
        let (ya, yb) = (
            yr0 + (yr1 - yr0) * r as f64 / rows as f64,
            yr0 + (yr1 - yr0) * (r + 1) as f64 / rows as f64,
        );
        let (wa, wb) = (half(ya), half(yb));
        let n = ((2.0 * wa) / tile.0).round().max(1.0) as usize;
        let tw = 2.0 * wa / n as f64;
        let slope = ((yb - ya) / (wa - wb).max(1e-3)).atan();
        let len = ((yb - ya).powi(2) + (wa - wb).powi(2)).sqrt() * 1.35;
        let t = m.shape(
            soft_box(
                v3(-tw * 0.5 + 0.004, 0.0, -0.012),
                v3(tw * 0.5 - 0.004, len, 0.012),
                0.004,
            ),
            Stuff::CastIron,
        );
        for (_, turn) in sides(1.0) {
            for i in 0..n {
                let x = -wa + tw * (i as f64 + 0.5);
                let x = x * (1.0 - (x.abs() / wa).powi(6) * 0.0);
                let lean = DMat3::from_rotation_x(-(FRAC_PI_2 - slope));
                m.place(
                    t,
                    turn * v3(x * (wb / wa).max(0.0).sqrt().max(0.5), ya, wa + 0.02),
                    turn * lean,
                    DVec3::ONE,
                );
            }
        }
    }
    // hips of the roof as gilt rolls, a lantern gallery part way up
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let pts: Vec<DVec3> = (0..=12)
            .map(|i| {
                let y = yr0 + (yr1 - yr0) * f64::from(i) / 12.0;
                v3(sx * half(y), y, sz * half(y))
            })
            .collect();
        m.once(tube(&pts, 0.12 * k, 6), Stuff::Gilt);
    }
    let yg = yr0 + (yr1 - yr0) * 0.55;
    let hg = half(yg) + 0.35 * k;
    m.block(
        v3(-hg, yg - 0.15, -hg),
        v3(hg, yg + 0.05, hg),
        0.02,
        Stuff::CastIron,
    );
    for (_, turn) in sides(hg) {
        let n = 9;
        for j in 0..=n {
            let u = -hg + 2.0 * hg * f64::from(j) / f64::from(n);
            m.once(
                tube(
                    &[turn * v3(u, yg, hg), turn * v3(u, yg + 0.9 * k, hg)],
                    0.035,
                    4,
                ),
                Stuff::Gilt,
            );
        }
        m.once(
            tube(
                &[
                    turn * v3(-hg, yg + 0.9 * k, hg),
                    turn * v3(hg, yg + 0.9 * k, hg),
                ],
                0.05,
                5,
            ),
            Stuff::Gilt,
        );
    }
    // finial: orb and cross
    let fin = [
        v2(0.3 * k, 0.0),
        v2(0.18 * k, 0.6 * k),
        v2(0.14 * k, 1.4 * k),
        v2(0.32 * k, 1.6 * k),
        v2(0.35 * k, 1.9 * k),
        v2(0.2 * k, 2.15 * k),
        v2(0.06 * k, 2.25 * k),
        v2(0.06 * k, 3.2 * k),
        v2(0.0, 3.25 * k),
    ];
    let fid = m.shape(lathe(&fin, DVec3::ZERO, 12), Stuff::Gilt);
    m.stand(fid, v3(0.0, yr1, 0.0), 0.0);
    let cross = m.shape(
        soft_box(v3(-0.4 * k, 0.0, -0.04), v3(0.4 * k, 0.1 * k, 0.04), 0.01),
        Stuff::Gilt,
    );
    m.stand(cross, v3(0.0, yr1 + 2.75 * k, 0.0), 0.0);
    m.bears = bb;

    // ---- floors: the clock room and the belfry ----
    for (y, hgt) in [
        (p.clock[0], p.clock[1] - p.clock[0]),
        (p.clock[1], p.belfry - p.clock[1]),
    ] {
        let r = h - 1.5;
        m.storeys.push(Storey {
            outline: vec![v2(-r, -r), v2(r, -r), v2(r, r), v2(-r, r)],
            holes: vec![],
            elevation: y,
            height: hgt,
        });
        m.block(v3(-r, y - 0.3, -r), v3(r, y, r), 0.01, Stuff::Timber);
    }
    m.bears = false;
    m.block(
        v3(-h + 1.5, p.plinth, -h + 1.5),
        v3(h - 1.5, p.clock[1] - 0.4, h - 1.5),
        0.0,
        Stuff::Dark,
    );
    m.bears = true;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tower_has_the_published_sizes() {
        let s = ClockTowerSpec::default();
        let m = elizabeth_tower(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // 96 m high, 12 m square with its corner strips and plinth
        assert!((hi.y - 96.0).abs() < 96.0 * 0.02, "height {}", hi.y);
        assert!(
            (hi.x - lo.x - 12.0) < 2.5 && hi.x - lo.x > 12.0,
            "width {}",
            hi.x - lo.x
        );
        assert!(m.pieces.len() < 40_000, "{}", m.pieces.len());
    }

    #[test]
    fn other_sizes_build() {
        for k in [0.6, 1.4] {
            let s = ClockTowerSpec {
                side: 12.0 * k,
                height: 96.0 * k,
                dial_centre: 54.9 * k,
                dial: 6.9 * k,
                ..Default::default()
            };
            elizabeth_tower(&s).unwrap();
        }
    }
}

/// London's landmarks, for [`crate::landmark_set::SETS`].
pub const SET: &[crate::landmark_set::Landmark] = &[
    crate::landmark_set::Landmark {
        id: "elizabeth_tower",
        name: "Elizabeth Tower (Big Ben)",
        place: "London",
        year: 1859,
        style: "Gothic Revival",
        build: || crate::landmark_set::built(elizabeth_tower(&ClockTowerSpec::default())),
    },
    crate::landmark_set::Landmark {
        id: "tower_bridge",
        name: "Tower Bridge",
        place: "London",
        year: 1894,
        style: "Gothic Revival, steel",
        build: || {
            crate::landmark_set::built(crate::city_tower_bridge::tower_bridge(&Default::default()))
        },
    },
    crate::landmark_set::Landmark {
        id: "crystal_palace",
        name: "Crystal Palace (section)",
        place: "London, Hyde Park",
        year: 1851,
        style: "Iron and glass",
        build: || {
            crate::landmark_set::built(crate::city_crystal_palace::crystal_palace(
                &Default::default(),
            ))
        },
    },
];
