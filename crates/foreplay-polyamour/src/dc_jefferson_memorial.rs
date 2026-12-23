// SPDX-License-Identifier: MPL-2.0
//! The Thomas Jefferson Memorial (`foreplay-polyamour::dc_jefferson_memorial`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published facts (National Park Service, "Thomas Jefferson Memorial Features"; Wikipedia
//! "Jefferson Memorial"): about 165 ft across; a circular colonnade of 26 Ionic columns 5 ft 3 in
//! thick, a portico of 12 more, eight across the front (seven bays) and two bays deep, under a
//! pediment; four openings into the open rotunda with four columns in each; a shallow dome of
//! Indiana limestone, coffered low down inside and smooth above; white Imperial Danby marble
//! outside, white Georgia marble inside with a dentiled cornice, a pink Tennessee marble floor;
//! the frieze inside carries "I have sworn upon the altar of God eternal hostility against every
//! form of tyranny over the mind of man"; granite and marble terraces and steps with granite
//! buttresses rise from the Tidal Basin. The height (129 ft), the column height (41 ft), the
//! chamber (86 ft across), the floor's height over the plaza and the dome's thickness are commonly
//! quoted figures or read from photographs. The portico looks along +Z (north, over the Tidal
//! Basin); Y = 0 is the plaza.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::lathe;
use crate::classical::{ClassicalError, Order, check_count, check_size};
use crate::classical_column::{ColumnSpec, column_shapes, stand_column};
use crate::classical_run::{
    GableSpec, PedimentSpec, column_axes, gable_roof, pediment, press_stack,
};
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, ashlar, flight};
use crate::roman_arch::{Coffer, DomeSpec, dome};
use crate::us_stone::*;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::TAU;

const FT: f64 = 0.3048;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JeffersonSpec {
    /// Across the colonnade's top step.
    pub diameter: f64,
    /// Plaza to the top of the dome.
    pub height: f64,
    pub columns: u32,
    pub column: f64,
    pub column_height: f64,
    /// Axis distance in the portico.
    pub bay: f64,
    /// Across the chamber inside.
    pub chamber: f64,
    /// Plaza to the floor of the colonnade.
    pub floor: f64,
    pub steps: u32,
    pub stuff: Stuff,
}

impl Default for JeffersonSpec {
    fn default() -> Self {
        Self {
            diameter: 165.0 * FT,
            height: 129.0 * FT,
            columns: 26,
            column: 5.25 * FT,
            column_height: 41.0 * FT,
            bay: 12.0 * FT,
            chamber: 86.0 * FT,
            floor: 18.0 * FT,
            steps: 30,
            stuff: Stuff::Marble,
        }
    }
}

impl JeffersonSpec {
    fn check(&self) -> Result<(), ClassicalError> {
        let d = self.column;
        check_size("column", d, 0.3, 4.0)?;
        check_size("column_height", self.column_height, 6.0 * d, 11.0 * d)?;
        check_size("bay", self.bay, 2.0 * d, 4.5 * d)?;
        check_count("columns", self.columns, 8, 60)?;
        check_size(
            "diameter",
            self.diameter,
            7.0 * self.bay * 1.15,
            self.diameter.max(1.0) * 1.0,
        )?;
        check_size("chamber", self.chamber, 4.0, self.diameter - 10.0 * d)?;
        check_size("floor", self.floor, 1.0, self.column_height)?;
        let spring = self.floor + self.column_height + Order::Ionic.canon().entablature() * d + 1.0;
        check_size(
            "height",
            self.height,
            spring + self.chamber * 0.5 + 0.8,
            spring + self.chamber * 0.5 + 8.0,
        )
    }
}

/// Builds it. Errors if the sizes do not fit together.
pub fn jefferson_memorial(s: &JeffersonSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let st = s.stuff;
    let d = s.column;
    let k = s.diameter / (165.0 * FT);
    let floor = s.floor;
    let rs = s.diameter * 0.5; // top step
    let rc = rs - 1.2 * d; // column axes
    let hx = 3.5 * s.bay; // portico half span on the axes
    let zb = (rc * rc - hx * hx).max(0.0).sqrt();
    let zf = zb + 2.0 * s.bay;
    let ri = s.chamber * 0.5;
    let wall_t = 1.9 * k;
    let ro = ri + wall_t;

    // ---- podium: a drum of granite with three marble steps round the top, the portico's base ----
    let granite = AshlarSpec {
        thick: 1.4 * k,
        course: 0.6 * k,
        length: 2.2 * k,
        edge: 0.03,
        stuff: Stuff::Granite,
    };
    let marble = AshlarSpec {
        thick: 1.2 * k,
        course: 0.6 * k,
        length: 2.2 * k,
        edge: 0.012,
        stuff: st,
    };
    let rise = 0.42 * k;
    let base_top = floor - 3.0 * rise;
    // the drum leaves the front open for the portico's base and the great flight
    let front_half = (hx + 2.0 * d) / (rs + 1.3);
    let arc = |r: f64, y: [f64; 2], spec: &AshlarSpec, m: &mut BuildingModel, b: &mut Blocks| {
        let face = Face::Arc {
            centre: DVec3::ZERO,
            radius: r,
            start: front_half,
        };
        let len = (TAU - 2.0 * front_half) * r;
        ashlar(m, b, &face, [0.0, len], y, &[], spec);
    };
    arc(
        rs + 3.0 * 0.45 * k,
        [0.0, base_top],
        &granite,
        &mut m,
        &mut b,
    );
    for i in 0..3 {
        let g = 0.45 * k * f64::from(2 - i);
        let y0 = base_top + rise * f64::from(i);
        arc(
            rs + g,
            [y0, y0 + rise],
            &AshlarSpec {
                thick: 1.0 * k,
                course: rise,
                ..marble
            },
            &mut m,
            &mut b,
        );
    }
    // the portico's base: a block in front of the drum up to the floor
    let px = hx + 1.6 * d;
    let pz = zf + 1.3 * d;
    {
        let mut p = BuildingModel {
            bears: true,
            ..Default::default()
        };
        let h = DVec2::new(px, (pz - zb * 0.6) * 0.5);
        let mut holes: [Vec<Hole>; 4] = Default::default();
        holes[0].push(Hole {
            u: [-px + 2.6 * k, px - 2.6 * k],
            y: [0.0, floor + 0.1],
        });
        rect_walls(&mut p, &mut b, h, [0.0, floor - 0.5 * k], &holes, &granite);
        m.append(&p, DVec3::new(0.0, 0.0, (pz + zb * 0.6) * 0.5), 0.0);
    }
    // fill and the floor: pink Tennessee marble inside, white under the colonnade
    // (the fill carries the floor down to the ground)
    let disc: Vec<DVec2> = (0..72)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(i) / 72.0;
            DVec2::new(a.cos(), a.sin()) * (rs - 0.2)
        })
        .collect();
    fill_cells(&mut m, &disc, [0.0, floor - 0.5 * k], 9.0, Stuff::Concrete);
    blocks(
        &mut m,
        DVec3::new(-px + 1.0, 0.0, zb * 0.6),
        DVec3::new(px - 1.0, floor - 0.5 * k, pz - 1.0),
        DVec3::new(9.0, 9.0, 9.0),
        0.01,
        Stuff::Concrete,
    );
    m.bears = true;
    let paving = |m: &mut BuildingModel, r0: f64, r1: f64, n: u32, tint: f32| {
        m.tint = tint;
        let ring = |r: f64, a: f64| DVec3::new(a.sin() * r, 0.0, a.cos() * r);
        for i in 0..n {
            let (a0, a1) = (
                TAU * f64::from(i) / f64::from(n),
                TAU * f64::from(i + 1) / f64::from(n),
            );
            let lo = [
                ring(r0, a0 + 0.001),
                ring(r1, a0 + 0.001),
                ring(r1, a1 - 0.001),
                ring(r0, a1 - 0.001),
            ];
            let bottom: Vec<DVec2> = lo.iter().map(|p| DVec2::new(p.x, p.z)).collect();
            m.once(
                loft_stone(&bottom, &bottom, floor - 0.5 * k, floor, 0.008),
                st,
            );
        }
        m.tint = 0.0;
    };
    paving(&mut m, 0.0, ri * 0.45, 12, 0.97);
    paving(&mut m, ri * 0.45, ro, 48, 0.97);
    paving(&mut m, ro, rs, 96, 0.0);
    slabs(
        &mut m,
        DVec2::new(-px, zb * 0.6),
        DVec2::new(px, pz),
        [floor - 0.5 * k, floor],
        2.2 * k,
        0.006,
        st,
    );

    // the great flight down to the plaza, between granite buttresses
    let flight_w = 2.0 * (px - 2.6 * k);
    let tread = 0.40 * k;
    flight(
        &mut m,
        DVec3::new(0.0, floor, pz),
        flight_w,
        floor,
        s.steps,
        tread,
        st,
    );
    let foot = pz + tread * f64::from(s.steps - 1);
    for side in [-1.0, 1.0] {
        let x = side * (px - 1.3 * k);
        m.block(
            DVec3::new(x - 1.3 * k, 0.0, pz - 0.2),
            DVec3::new(x + 1.3 * k, floor * 0.55, foot),
            0.03,
            Stuff::Granite,
        );
        m.block(
            DVec3::new(x - 1.45 * k, floor * 0.55, foot - 4.0 * k),
            DVec3::new(x + 1.45 * k, floor * 0.55 + 0.4 * k, foot + 0.15),
            0.02,
            Stuff::Granite,
        );
    }

    // ---- the circular colonnade ----
    let col = ColumnSpec {
        order: Order::Ionic,
        diameter: d,
        height: Some(s.column_height),
        fluted: true,
        swag: false,
        stuff: st,
    };
    let n = 144;
    let circle = |r: f64, y: f64| -> Vec<DVec3> {
        (0..n)
            .map(|i| {
                let a = TAU * f64::from(i) / f64::from(n);
                DVec3::new(a.sin() * r, y, a.cos() * r)
            })
            .collect()
    };
    let portico_a = (hx / rc).asin();
    let free = TAU - 2.0 * portico_a;
    let gap = free / f64::from(s.columns + 1);
    // stations along the polygon run in metres: angle * (run length / TAU)
    let run_len = {
        let pts = circle(rc, 0.0);
        (0..n as usize)
            .map(|i| (pts[(i + 1) % n as usize] - pts[i]).length())
            .sum::<f64>()
    };
    let axes: Vec<f64> = (1..=s.columns)
        .map(|i| (portico_a + gap * f64::from(i)) / TAU * run_len)
        .collect();
    let cornice = columns_with_plain_frieze(
        &mut m,
        &circle(rc, floor),
        true,
        &axes,
        &col,
        1.0,
        0.9 * d + 1.2,
        2.4 * k,
    );

    // ---- the portico ----
    let leg = zf - zb;
    let mut pax = vec![0.0, s.bay];
    let front = column_axes(8, 2.0 * hx, 0.0);
    pax.extend(front.iter().map(|a| leg + a));
    pax.extend([leg + 2.0 * hx + s.bay, leg + 2.0 * hx + leg]);
    pax.dedup_by(|a, b| (*a - *b).abs() < 0.01);
    let ppts = vec![
        DVec3::new(-hx, floor, zb),
        DVec3::new(-hx, floor, zf),
        DVec3::new(hx, floor, zf),
        DVec3::new(hx, floor, zb),
    ];
    let ptop = columns_with_plain_frieze(
        &mut m,
        &ppts,
        false,
        &pax,
        &col,
        1.0,
        0.9 * d + 0.6,
        2.4 * k,
    );
    let shapes = column_shapes(&mut m, &col);
    let neck = shapes.neck;
    pediment(
        &mut m,
        &PedimentSpec {
            order: Order::Ionic,
            diameter: d,
            half: hx + neck,
            pitch: 0.25,
            front: zf + neck - 0.02,
            foot: ptop,
            back: 0.7,
            stone: 1.9,
            stuff: st,
        },
    );
    let out = (Order::Ionic.canon().projection - 0.08) * d;
    gable_roof(
        &mut m,
        &GableSpec {
            half: hx + neck + out - 0.02,
            eaves: ptop,
            pitch: 0.25,
            from: zb - 2.0 * k,
            to: zf + neck - 0.15,
            tile: DVec2::new(1.2, 1.5),
            thick: 0.04,
            antefixes: false,
            stuff: Stuff::Lead,
        },
    );
    slabs(
        &mut m,
        DVec2::new(-hx + neck, zb - 1.0),
        DVec2::new(hx - neck, zf - neck),
        [cornice - 0.6 * k, cornice - 0.25 * k],
        2.4 * k,
        0.01,
        st,
    );

    // ---- the chamber's wall, open on four sides with four columns in each opening ----
    let spring = cornice + 1.0 * k;
    let open_w = 4.0 * s.bay * 0.86;
    let inner = ColumnSpec {
        order: Order::Ionic,
        diameter: d * 0.82,
        height: Some(s.column_height),
        fluted: true,
        swag: false,
        stuff: st,
    };
    let ishapes = column_shapes(&mut m, &inner);
    {
        let face = Face::Arc {
            centre: DVec3::ZERO,
            radius: ro,
            start: 0.0,
        };
        let len = TAU * ro;
        let mut holes = Vec::new();
        for q in 0..4 {
            let c = len * f64::from(q) / 4.0;
            let hw = open_w * 0.5 * ro / ri;
            holes.push(Hole {
                u: [c - hw, c + hw],
                y: [floor, floor + s.column_height],
            });
        }
        // the first opening straddles u = 0: shift the run so it starts in a wall
        let shift = len / 8.0;
        let face = match face {
            Face::Arc { centre, radius, .. } => Face::Arc {
                centre,
                radius,
                start: -shift / radius,
            },
            f => f,
        };
        let holes: Vec<Hole> = holes
            .iter()
            .map(|h| Hole {
                u: [
                    (h.u[0] + shift).rem_euclid(len),
                    (h.u[1] + shift).rem_euclid(len),
                ],
                y: h.y,
            })
            .collect();
        let wall = AshlarSpec {
            thick: wall_t,
            course: 0.6 * k,
            length: 2.0 * k,
            edge: 0.01,
            stuff: st,
        };
        ashlar(
            &mut m,
            &mut b,
            &face,
            [0.0, len],
            [floor, spring],
            &holes,
            &wall,
        );
        for q in 0..4 {
            let a = TAU * f64::from(q) / 4.0;
            for j in 0..4 {
                let t = (f64::from(j) - 1.5) / 4.0 * open_w;
                let r = ri + wall_t * 0.5;
                let aa = a + t / r;
                let ids = stand_column(
                    &mut m,
                    &ishapes,
                    DVec3::new(aa.sin() * r, floor, aa.cos() * r),
                    aa,
                    DVec3::ONE,
                );
                press_stack(&mut m, &ids);
            }
        }
    }
    // the roof over the walk between the colonnade and the chamber
    {
        let r0 = ro;
        let r1 = rc + 0.6 * d;
        let nseg = 72;
        for i in 0..nseg {
            let (a0, a1) = (
                TAU * f64::from(i) / f64::from(nseg),
                TAU * f64::from(i + 1) / f64::from(nseg),
            );
            let p = |r: f64, a: f64| DVec2::new(a.sin() * r, a.cos() * r);
            let ring = [p(r0, a0), p(r1, a0), p(r1, a1), p(r0, a1)];
            m.once(
                loft_stone(&ring, &ring, cornice - 0.6 * k, cornice - 0.25 * k, 0.008),
                st,
            );
        }
    }
    // the attic over the colonnade, and three stepped rings round the dome's foot
    let attic_h = 2.4 * k;
    {
        let face = Face::Arc {
            centre: DVec3::ZERO,
            radius: rc + 0.2 * d,
            start: 0.0,
        };
        let len = TAU * (rc + 0.2 * d);
        ashlar(
            &mut m,
            &mut b,
            &face,
            [0.0, len],
            [cornice - 0.25 * k, cornice - 0.25 * k + attic_h],
            &[],
            &AshlarSpec {
                thick: 0.9 * k,
                ..marble
            },
        );
    }
    let ring_top = cornice - 0.25 * k + attic_h;
    for i in 0..3 {
        let r = ro + 0.9 * k * f64::from(3 - i) + 1.2 * k;
        let y0 = ring_top + 0.9 * k * f64::from(i);
        let face = Face::Arc {
            centre: DVec3::ZERO,
            radius: r,
            start: 0.0,
        };
        ashlar(
            &mut m,
            &mut b,
            &face,
            [0.0, TAU * r],
            [y0 - if i == 0 { attic_h } else { 0.0 }, y0 + 0.9 * k],
            &[],
            &AshlarSpec {
                thick: r - ro + 0.2,
                course: 0.9 * k,
                length: 2.2 * k,
                edge: 0.01,
                stuff: Stuff::Limestone,
            },
        );
    }

    // ---- the dome: coffered low down inside, smooth above, closed at the crown ----
    let top_t = (s.height - spring - ri).max(0.8);
    let around = 32;
    let mut rings = vec![0.0];
    let mut e: f64 = 0.0;
    for _ in 0..5 {
        e += TAU / f64::from(around) * e.cos() * 0.95;
        rings.push(e);
    }
    let last = 1.42;
    let from = e;
    rings.extend((1..=3).map(|i| from + (last - from) * f64::from(i) / 3.0));
    let coffers = (0..rings.len() - 1)
        .map(|i| {
            (i < 5).then_some(Coffer {
                steps: 4,
                rib: 0.11,
                deep: 0.85 * k,
                lean: 0.07,
            })
        })
        .collect();
    let spec = DomeSpec {
        radius: ri,
        rings,
        around,
        coffers,
        thick: [ro + 3.6 * k - ri, top_t],
        stuff: Stuff::Limestone,
    };
    dome(&mut m, DVec3::Y * spring, &spec);
    // the crown, closing the dome
    let cap_r = ri * last.cos() + 0.4;
    let cap_y = spring + ri * last.sin();
    m.once(
        lathe(
            &[
                DVec2::new(0.0, cap_y - 0.2),
                DVec2::new(cap_r + top_t * 0.2, cap_y - 0.2),
                DVec2::new(cap_r * 0.7, s.height - 0.05),
                DVec2::new(0.0, s.height),
            ],
            DVec3::ZERO,
            48,
        ),
        Stuff::Limestone,
    );

    // ---- inside: dentiled cornice, the frieze with its words, the statue's pedestal ----
    let frieze = "I HAVE SWORN UPON THE ALTAR OF GOD ETERNAL HOSTILITY AGAINST EVERY FORM OF TYRANNY OVER THE MIND OF MAN";
    let cap = 0.62 * k;
    // centred on the back wall, facing the entrance
    let mid = std::f64::consts::PI;
    // letters and dentils are set on the wall, they carry nothing
    m.bears = false;
    m.once(
        crate::us_letters::cut_arc(
            frieze,
            DVec3::ZERO,
            ri - 0.002,
            mid,
            spring - 1.6 * k,
            cap,
            cap * 0.05,
        ),
        Stuff::Lead,
    );
    for i in 0..around * 4 {
        let a = TAU * f64::from(i) / f64::from(around * 4);
        let p =
            DVec3::new(a.sin(), 0.0, a.cos()) * (ri - 0.08 * k) + DVec3::Y * (spring - 0.55 * k);
        let bx = 0.08 * k;
        let q = DVec3::new(a.cos(), 0.0, -a.sin()) * bx;
        let lo = p - q - DVec3::new(a.sin(), 0.0, a.cos()) * 0.1 * k;
        let hi = p + q + DVec3::Y * 0.16 * k;
        m.block(lo.min(hi), lo.max(hi), 0.004, st);
    }
    m.bears = true;
    // the cornice ring under the dome's spring, in 32 stones
    crate::classical_wall::ring_slab(
        &mut m,
        DVec3::ZERO,
        [ri - 0.4 * k, ri + 0.002],
        [0.0, TAU],
        [spring - 0.35 * k, spring],
        32,
        0.01,
        st,
    );
    // the statue's pedestal of black granite
    let ped = DVec3::new(6.0 * FT * k, 6.0 * FT * k, 6.0 * FT * k);
    m.block(
        DVec3::new(-ped.x * 0.5, floor, -ped.z * 0.5),
        DVec3::new(ped.x * 0.5, floor + ped.y, ped.z * 0.5),
        0.02,
        Stuff::Slate,
    );
    // the bronze statue, 19 ft, facing the portico: our own standing figure in a long coat
    if let Ok(mut fig) = crate::dc_lincoln_statue::standing_figure(1743, 19.0 * FT * k) {
        for v in &mut fig.vertices {
            v.pos[1] += (floor + ped.y) as f32;
        }
        crate::nyc_liberty_figure::plates(&mut m, &fig, 2.2 * k, 0.0095 * k, Stuff::Bronze);
    }
    seal_model(&mut m);
    // the platform and the rotunda
    storeys(&mut m, &[floor]);
    Ok(m)
}
