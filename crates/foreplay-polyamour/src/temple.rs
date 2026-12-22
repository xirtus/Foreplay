// SPDX-License-Identifier: MPL-2.0
//! Greek and Roman temples (`foreplay-polyamour::temple`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The default is in the class of the Parthenon: 8 by 17 Doric columns 10.43 m high on a
//! stylobate of 30.88 by 69.50 m, lower diameter 1.905 m, entablature 3.29 m, three steps of
//! about 0.52 m (published surveys, e.g. Balanos and Orlandos). The Roman setting is in the
//! class of the Maison Carree in Nimes: 6 by 11 Corinthian columns, a podium of about 26.4 by
//! 13.5 m, columns about 9 m high, the rear ones half sunk into the cella wall.
//! The front looks along +Z. Y = 0 is the ground at the lowest step.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::classical::*;
use crate::classical_column::*;
use crate::classical_run::*;
use crate::classical_wall::*;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TempleKind {
    /// Steps on all sides, columns all round a free-standing cella with a porch at each end.
    Peripteral,
    /// High podium with steps at the front only; rear columns engaged in the cella wall.
    Podium,
}

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TempleSpec {
    pub kind: TempleKind,
    pub order: Order,
    /// Columns across the front, corners included.
    pub front: u32,
    /// Columns along the side, corners included.
    pub flank: u32,
    /// Floor on which the columns stand.
    pub width: f64,
    pub length: f64,
    pub column_height: f64,
    pub diameter: f64,
    /// How much closer the corner columns stand.
    pub contraction: f64,
    /// Height of all steps, or of the podium.
    pub base: f64,
    /// Rise over run of the roof.
    pub pitch: f64,
    pub stuff: Stuff,
}

impl Default for TempleSpec {
    fn default() -> Self {
        Self {
            kind: TempleKind::Peripteral,
            order: Order::GreekDoric,
            front: 8,
            flank: 17,
            width: 30.88,
            length: 69.50,
            column_height: 10.43,
            diameter: 1.905,
            contraction: 0.61,
            base: 1.58,
            pitch: 0.24,
            stuff: Stuff::Marble,
        }
    }
}

impl TempleSpec {
    pub fn roman() -> Self {
        Self {
            kind: TempleKind::Podium,
            order: Order::Corinthian,
            front: 6,
            flank: 11,
            width: 13.54,
            length: 26.42,
            column_height: 8.96,
            diameter: 0.90,
            contraction: 0.0,
            base: 2.85,
            pitch: 0.36,
            stuff: Stuff::Limestone,
        }
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check_count("front", self.front, 4, 16)?;
        check_count("flank", self.flank, 4, 32)?;
        check_size("diameter", self.diameter, 0.3, 4.0)?;
        let d = self.diameter;
        check_size(
            "width",
            self.width,
            d * 1.9 * f64::from(self.front - 1),
            d * 8.0 * f64::from(self.front),
        )?;
        check_size(
            "length",
            self.length,
            d * 1.9 * f64::from(self.flank - 1),
            d * 8.0 * f64::from(self.flank),
        )?;
        check_size("column_height", self.column_height, 4.0 * d, 12.0 * d)?;
        check_size("contraction", self.contraction, 0.0, d)?;
        check_size("base", self.base, 0.3, 12.0)?;
        check_size("pitch", self.pitch, 0.12, 0.6)
    }
    /// Half distances between the axes of the corner columns.
    pub fn half_axes(&self) -> DVec2 {
        let e = self.diameter
            * if self.order == Order::GreekDoric {
                0.535
            } else {
                0.76
            };
        v2(self.width * 0.5 - e, self.length * 0.5 - e)
    }
    /// Top of the level cornice.
    pub fn cornice_top(&self) -> f64 {
        self.base + self.column_height + self.order.canon().entablature() * self.diameter
    }
}

fn four(hx: f64, hz: f64) -> [(Face, f64); 4] {
    [
        (
            Face::Flat {
                origin: v3(0.0, 0.0, hz),
                out: DVec3::Z,
            },
            hx,
        ),
        (
            Face::Flat {
                origin: v3(hx, 0.0, 0.0),
                out: DVec3::X,
            },
            hz,
        ),
        (
            Face::Flat {
                origin: v3(0.0, 0.0, -hz),
                out: DVec3::NEG_Z,
            },
            hx,
        ),
        (
            Face::Flat {
                origin: v3(-hx, 0.0, 0.0),
                out: DVec3::NEG_X,
            },
            hz,
        ),
    ]
}

fn around(hx: f64, hz: f64, y: f64) -> Run {
    Run::new(
        vec![
            v3(-hx, y, hz),
            v3(hx, y, hz),
            v3(hx, y, -hz),
            v3(-hx, y, -hz),
        ],
        true,
    )
}

/// Slabs from corner to corner of a level rectangle.
fn floor(m: &mut BuildingModel, lo: DVec2, hi: DVec2, y: [f64; 2], size: DVec2, stuff: Stuff) {
    let n = ((hi - lo) / size).round().max(DVec2::ONE);
    let e = (hi - lo) / n;
    let s = m.shape(
        cube(
            v3(e.x * 0.5 - 0.0008, (y[1] - y[0]) * 0.5, e.y * 0.5 - 0.0008),
            0.006,
        ),
        stuff,
    );
    for i in 0..n.x as usize {
        for j in 0..n.y as usize {
            m.stand(
                s,
                v3(
                    lo.x + e.x * (i as f64 + 0.5),
                    (y[0] + y[1]) * 0.5,
                    lo.y + e.y * (j as f64 + 0.5),
                ),
                0.0,
            );
        }
    }
}

/// Walls of a cella with a door in the front, blocks right through.
fn cella(
    m: &mut BuildingModel,
    b: &mut Blocks,
    h: DVec2,
    zmid: f64,
    y: [f64; 2],
    door: DVec2,
    s: &AshlarSpec,
) {
    let at = m.pieces.len();
    for (i, (f, e)) in four(h.x, h.y).into_iter().enumerate() {
        let e = if i % 2 == 0 { e } else { e - s.thick };
        let holes = if i == 0 {
            vec![Hole {
                u: [-door.x * 0.5, door.x * 0.5],
                y: [y[0], y[0] + door.y],
            }]
        } else {
            vec![]
        };
        ashlar(m, b, &f, [-e, e], y, &holes, s);
    }
    m.pieces[at..]
        .iter_mut()
        .for_each(|p| p.m[2][3] += zmid as f32);
}

/// Builds a temple.
pub fn temple(s: &TempleSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let (d, st, h) = (s.diameter, s.stuff, s.half_axes());
    let (hw, hl, y0) = (s.width * 0.5, s.length * 0.5, s.base);
    let greek = s.kind == TempleKind::Peripteral;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let neck = d * 0.5 * s.order.canon().top;
    let top = s.cornice_top();
    let ceil = y0 + s.column_height + s.order.canon().architrave * d;

    // ---- steps or podium ----
    if greek {
        let n = (s.base / 0.527).round().max(1.0);
        let (r, t) = (s.base / n, 0.70);
        for i in 0..n as usize {
            let g = t * (n - 1.0 - i as f64);
            let spec = AshlarSpec {
                thick: 1.6,
                course: r,
                length: 2.15,
                edge: 0.012,
                stuff: st,
            };
            for (k, (f, e)) in four(hw + g, hl + g).into_iter().enumerate() {
                let e = if k % 2 == 0 { e } else { e - 1.6 };
                ashlar(
                    &mut m,
                    &mut b,
                    &f,
                    [-e, e],
                    [r * i as f64, r * (i + 1) as f64],
                    &[],
                    &spec,
                );
            }
        }
        // rougher courses that carry the steps, seen where the rock falls away
        let g = t * (n - 1.0) + 0.12;
        let spec = AshlarSpec {
            thick: 1.4,
            course: 0.5,
            length: 1.3,
            edge: 0.03,
            stuff: Stuff::Limestone,
        };
        for (k, (f, e)) in four(hw + g, hl + g).into_iter().enumerate() {
            let e = if k % 2 == 0 { e } else { e - 1.4 };
            ashlar(&mut m, &mut b, &f, [-e, e], [-2.5, 0.0], &[], &spec);
        }
        floor(
            &mut m,
            v2(-hw + 1.6, -hl + 1.6),
            v2(hw - 1.6, hl - 1.6),
            [y0 - 0.35, y0],
            v2(1.3, 1.75),
            st,
        );
    } else {
        let spec = AshlarSpec {
            thick: 0.9,
            course: 0.52,
            length: 1.5,
            edge: 0.008,
            stuff: st,
        };
        let (hx, hz) = (hw - 0.05, hl - 0.05);
        for (k, (f, e)) in four(hx, hz).into_iter().enumerate() {
            let e = if k % 2 == 0 { e } else { e - 0.9 };
            ashlar(&mut m, &mut b, &f, [-e, e], [-0.6, y0 - 0.30], &[], &spec);
        }
        let run = around(hx, hz, 0.0);
        let k = s.base / 2.85;
        let foot = [
            v2(-0.1, 0.0),
            v2(0.26, 0.0),
            v2(0.26, 0.24),
            v2(0.24, 0.26),
            v2(0.20, 0.27),
            v2(0.20, 0.36),
            v2(0.10, 0.44),
            v2(0.09, 0.50),
            v2(0.03, 0.53),
            v2(0.0, 0.58),
            v2(-0.1, 0.58),
        ]
        .map(|p| p * k);
        let cap = [
            v2(-0.6, 0.0),
            v2(0.0, 0.0),
            v2(0.03, 0.02),
            v2(0.05, 0.08),
            v2(0.13, 0.12),
            v2(0.14, 0.13),
            v2(0.14, 0.24),
            v2(0.17, 0.27),
            v2(0.17, 0.30),
            v2(-0.6, 0.30),
        ];
        for (p, y) in [(&foot, 0.0)]
            .into_iter()
            .map(|(p, y)| (p.to_vec(), y))
            .chain([(cap.to_vec(), y0 - 0.30)])
        {
            for (a, c) in run.stones(1.9, &[]) {
                let f = run
                    .frames(a + 0.001, c - 0.001)
                    .into_iter()
                    .map(|f| Frame {
                        at: f.at + DVec3::Y * y,
                        ..f
                    })
                    .collect::<Vec<_>>();
                m.once(run_profile(&p, &f, false), st);
            }
        }
        floor(
            &mut m,
            v2(-hx + 0.6, -hz + 0.6),
            v2(hx - 0.6, hz - 0.6),
            [y0 - 0.30, y0],
            v2(1.2, 1.2),
            st,
        );
        // front steps between two cheeks
        let steps = (s.base / 0.19).round().max(2.0) as u32;
        let cheek = 1.1 * d;
        flight(
            &mut m,
            v3(0.0, y0, hl + 0.12),
            s.width - 2.0 * cheek,
            s.base,
            steps,
            0.31,
            st,
        );
        let deep = 0.31 * f64::from(steps) * 0.62;
        for e in [-1.0, 1.0] {
            let x = e * (hw - cheek * 0.5);
            m.block(
                v3(x - cheek * 0.5, -0.6, hl - 0.04),
                v3(x + cheek * 0.5, y0 - 0.28, hl + deep),
                0.01,
                st,
            );
            m.block(
                v3(x - cheek * 0.5 - 0.1, y0 - 0.28, hl + 0.13),
                v3(x + cheek * 0.5 + 0.1, y0, hl + deep + 0.1),
                0.02,
                st,
            );
        }
    }

    // ---- columns and entablature ----
    let run = around(h.x, h.y, y0);
    let mut axes = Vec::new();
    let mut from = 0.0;
    for (n, l) in [
        (s.front, 2.0 * h.x),
        (s.flank, 2.0 * h.y),
        (s.front, 2.0 * h.x),
        (s.flank, 2.0 * h.y),
    ] {
        let a = column_axes(n, l, s.contraction);
        axes.extend(a[..a.len() - 1].iter().map(|x| x + from));
        from += l;
    }
    let column = ColumnSpec {
        height: Some(s.column_height),
        ..ColumnSpec::new(s.order, d, st)
    };
    colonnade(
        &mut m,
        &run,
        &ColonnadeSpec {
            column,
            axes,
            triglyphs_between: 1,
            tall: 1.0,
            back: neck,
            stone: if greek { 2.1 } else { 1.6 },
            crown: false,
        },
    );

    // ---- cella ----
    let (inner, zmid) = if greek {
        let c = v2(s.width * 0.3515, s.length * 0.354);
        // two low steps and a porch of smaller columns at each end
        let (sx, sz) = (c.x + 0.35, s.length * 0.4305);
        for (i, g) in [0.32, 0.0].into_iter().enumerate() {
            let spec = AshlarSpec {
                thick: 1.6,
                course: 0.35,
                length: 1.9,
                edge: 0.01,
                stuff: st,
            };
            for (k, (f, e)) in four(sx + g, sz + g).into_iter().enumerate() {
                let e = if k % 2 == 0 { e } else { e - 1.6 };
                ashlar(
                    &mut m,
                    &mut b,
                    &f,
                    [-e, e],
                    [y0 + 0.35 * i as f64, y0 + 0.35 * (i + 1) as f64],
                    &[],
                    &spec,
                );
            }
        }
        let (d2, h2) = (d * 0.864, s.column_height - 0.70);
        let cs = column_shapes(
            &mut m,
            &ColumnSpec {
                height: Some(h2),
                ..ColumnSpec::new(s.order, d2, st)
            },
        );
        let e = sx - 0.56 * d2;
        let n = (s.front - 2).max(2);
        for side in [-1.0, 1.0] {
            let z = side * (sz - 0.56 * d2);
            for x in column_axes(n, 2.0 * e, 0.3 * d2) {
                let ids = stand_column(&mut m, &cs, v3(x - e, y0 + 0.70, z), 0.0, DVec3::ONE);
                press_stack(&mut m, &ids);
            }
            for i in 0..n as usize - 1 {
                let x = |i: usize| -e + 2.0 * e * i as f64 / f64::from(n - 1);
                m.block(
                    v3(x(i) + 0.001, y0 + s.column_height, z - 0.7),
                    v3(x(i + 1) - 0.001, ceil, z + 0.7),
                    0.01,
                    st,
                );
            }
        }
        (c, 0.0)
    } else {
        // free porch of three bays, then the wall on the line of the columns
        let open = 2.0 * h.y / f64::from(s.flank - 1) * 3.0;
        (v2(h.x + 0.05, h.y + 0.05 - open * 0.5), -open * 0.5)
    };
    let low = if greek { y0 + 0.70 } else { y0 };
    let wall = AshlarSpec {
        thick: if greek { 1.17 } else { 0.7 },
        course: 0.52,
        length: 1.22,
        edge: 0.006,
        stuff: st,
    };
    let high = if greek { ceil } else { y0 + s.column_height };
    let door = if greek {
        v2(s.width * 0.159, s.column_height * 0.88)
    } else {
        v2(3.27, 6.88)
    };
    let door = v2(door.x.min(inner.x), door.y.min((high - low) * 0.92));
    cella(&mut m, &mut b, inner, zmid, [low, high], door, &wall);
    m.storeys.push(Storey {
        outline: rect(inner.x - wall.thick, inner.y - wall.thick)
            .map(|p| p - v2(0.0, zmid))
            .to_vec(),
        holes: vec![],
        elevation: low,
        height: high - low,
    });
    // ceiling over the walk and the porches
    let e = v2(h.x - neck, h.y - neck) - 0.002;
    floor(&mut m, -e, e, [ceil + 0.002, ceil + 0.35], v2(2.2, 2.2), st);
    m.bears = false;
    m.block(
        v3(
            -inner.x + wall.thick + 0.03,
            low,
            zmid - inner.y + wall.thick + 0.03,
        ),
        v3(
            inner.x - wall.thick - 0.03,
            ceil,
            zmid + inner.y - wall.thick - 2.2,
        ),
        0.001,
        Stuff::Dark,
    );
    m.bears = true;

    // ---- pediments and roof ----
    let c = s.order.canon();
    let out = (c.projection + if greek { 0.05 } else { -0.08 }) * d;
    let ped = PedimentSpec {
        order: s.order,
        diameter: d,
        half: h.x + neck,
        pitch: s.pitch,
        front: h.y + neck - if greek { 0.12 } else { 0.02 },
        foot: top,
        back: 0.7,
        stone: 1.9,
        stuff: st,
    };
    let mut p = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let ridge = pediment(&mut p, &ped);
    // palmettes on the peak and the corners
    let leaf = |k: f64| {
        let mut o: Vec<DVec2> = (0..=40)
            .map(|i| {
                let a = PI * (1.12 - 1.24 * f64::from(i) / 40.0);
                let r = 0.62 + 0.38 * (a - FRAC_PI_2).cos().max(0.0).powf(1.5);
                let l = 1.0 - 0.17 * (1.0 - (a * 5.5 + FRAC_PI_2).sin().abs()).powi(2);
                v2(a.cos() * r * l * 0.78, 0.55 + a.sin() * r * l) * k
            })
            .rev()
            .collect();
        o.extend([
            v2(-0.22 * k, 0.12 * k),
            v2(-0.34 * k, 0.0),
            v2(0.34 * k, 0.0),
            v2(0.22 * k, 0.12 * k),
        ]);
        crate::building_trim::plate(&o, -0.11 * k, 0.07 * k, 0.035 * k)
    };
    let k = 0.62 * d;
    let big = p.shape(leaf(k), st);
    let small = p.shape(leaf(k * 0.7), st);
    p.bears = false;
    let zf = ped.front + out * 0.55;
    p.block(
        v3(-0.36 * k, ridge - 0.12, zf - 0.3 * k),
        v3(0.36 * k, ridge + 0.10, zf + 0.3 * k),
        0.01,
        st,
    );
    p.stand(big, v3(0.0, ridge + 0.10, zf), 0.0);
    let ey = top + 0.30 * d;
    for e in [-1.0, 1.0] {
        let x = e * (ped.half + out * 0.75);
        p.block(
            v3(x - 0.3 * k, top + 0.06 * d, zf - 0.3 * k),
            v3(x + 0.3 * k, ey + 0.08, zf + 0.25 * k),
            0.01,
            st,
        );
        p.stand(small, v3(x, ey + 0.08, zf), 0.0);
    }
    merge(&mut m, &p, DVec3::ZERO, 0.0, 0);
    merge(&mut m, &p, DVec3::ZERO, PI, 0);
    let end = ped.front - 0.15;
    gable_roof(
        &mut m,
        &GableSpec {
            half: ped.half + out - 0.02,
            eaves: top,
            pitch: s.pitch,
            from: -end,
            to: end,
            tile: if greek {
                v2(0.68, 0.76)
            } else {
                v2(0.50, 0.60)
            },
            thick: 0.045,
            antefixes: greek,
            stuff: if greek { st } else { Stuff::Terracotta },
        },
    );
    Ok(m)
}
