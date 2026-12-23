// SPDX-License-Identifier: MPL-2.0
//! Berlin: the Brandenburg Gate (`foreplay-polyamour::city_berlin`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`brandenburg_gate`]: Langhans's gate of 1788-91. Published sizes: twelve fluted Doric columns,
//! six to each face, 13.5 m high with a lower diameter of 1.73 m; five passages, the middle one
//! 18 ft (5.65 m) and the others 12 ft 1 in (3.80 m) wide; the gate 11 m deep and 20.3 m high,
//! about 26 m to the top of the quadriga; 62.5 m wide with both wings; sixteen metopes on each
//! long face (German Wikipedia, "Brandenburger Tor"). The column bases, the attic steps and the
//! wings are estimated from public photographs. The quadriga itself is left for the sculpture
//! tools: only its plinth is here.
//! The east face (Pariser Platz) looks along +Z; Y = 0 is the paving.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::soft_box;
use crate::classical::*;
use crate::classical_column::*;
use crate::classical_run::*;
use crate::classical_wall::*;
use crate::temple::{TempleKind, TempleSpec, temple};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateSpec {
    /// Clear width of the middle passage, and of the four others.
    pub middle: f64,
    pub passage: f64,
    /// Column height with base and capital, and lower diameter.
    pub column_height: f64,
    pub diameter: f64,
    /// Over the column faces, front to back.
    pub depth: f64,
    /// Paving to the top of the attic.
    pub height: f64,
    /// Stand the guard houses at both ends.
    pub wings: bool,
    pub stuff: Stuff,
}

impl Default for GateSpec {
    fn default() -> Self {
        Self {
            middle: 5.65,
            passage: 3.80,
            column_height: 13.5,
            diameter: 1.73,
            depth: 11.0,
            height: 20.3,
            wings: true,
            stuff: Stuff::Sandstone,
        }
    }
}

/// Lines that follow from the spec.
#[derive(Clone, Debug, PartialEq)]
pub struct GatePlan {
    /// Column axes across, west to east is Z, these are X from left to right seen from the east.
    pub axes: Vec<f64>,
    /// Z of the column axes of the east face.
    pub row: f64,
    /// Top of the step the columns stand on.
    pub floor: f64,
    pub cornice_top: f64,
    pub attic_top: f64,
}

impl GateSpec {
    fn check(&self) -> Result<(), ClassicalError> {
        let d = self.diameter;
        check_size("diameter", self.diameter, 0.5, 4.0)?;
        check_size("middle", self.middle, 1.5 * d, 6.0 * d)?;
        check_size("passage", self.passage, 1.2 * d, 6.0 * d)?;
        check_size("column_height", self.column_height, 5.0 * d, 10.0 * d)?;
        check_size("depth", self.depth, 4.0 * d, 12.0 * d)?;
        let top = 0.3 + self.column_height + Order::Doric.canon().entablature() * d;
        check_size("height", self.height, top + 1.0, top + 8.0)
    }
    pub fn plan(&self) -> GatePlan {
        let d = self.diameter;
        let a = self.middle * 0.5 + d * 0.5;
        let b = a + self.passage + d;
        let c = b + self.passage + d;
        let floor = 0.3;
        let cornice_top = floor + self.column_height + Order::Doric.canon().entablature() * d;
        GatePlan {
            axes: vec![-c, -b, -a, a, b, c],
            row: self.depth * 0.5 - Order::Doric.canon().projection * d - d * 0.5,
            floor,
            cornice_top,
            attic_top: self.height,
        }
    }
}

/// Moulding run round a level rectangle, in stones about `stone` long.
fn band(m: &mut BuildingModel, h: DVec2, y: f64, profile: &[DVec2], stone: f64, stuff: Stuff) {
    let run = Run::new(
        vec![
            v3(-h.x, y, h.y),
            v3(h.x, y, h.y),
            v3(h.x, y, -h.y),
            v3(-h.x, y, -h.y),
        ],
        true,
    );
    for (a, c) in run.stones(stone, &[]) {
        m.once(
            run_profile(profile, &run.frames(a + 0.001, c - 0.001), false),
            stuff,
        );
    }
}

/// The four faces of a rectangle, each with its half length.
fn faces(h: DVec2) -> [(Face, f64); 4] {
    [
        (
            Face::Flat {
                origin: v3(0.0, 0.0, h.y),
                out: DVec3::Z,
            },
            h.x,
        ),
        (
            Face::Flat {
                origin: v3(h.x, 0.0, 0.0),
                out: DVec3::X,
            },
            h.y,
        ),
        (
            Face::Flat {
                origin: v3(0.0, 0.0, -h.y),
                out: DVec3::NEG_Z,
            },
            h.x,
        ),
        (
            Face::Flat {
                origin: v3(-h.x, 0.0, 0.0),
                out: DVec3::NEG_X,
            },
            h.y,
        ),
    ]
}

/// Ashlar box of four walls, the long faces whole and the short ones between them.
fn ashlar_box(m: &mut BuildingModel, b: &mut Blocks, h: DVec2, y: [f64; 2], s: &AshlarSpec) {
    for (i, (f, e)) in faces(h).into_iter().enumerate() {
        let e = if i % 2 == 0 { e } else { e - s.thick };
        if e > 0.05 {
            ashlar(m, b, &f, [-e, e], y, &[], s);
        }
    }
}

/// Builds the Brandenburg Gate, with its two guard houses when asked.
pub fn brandenburg_gate(s: &GateSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let p = s.plan();
    let (d, st) = (s.diameter, s.stuff);
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let c = Order::Doric.canon();
    let ax = *p.axes.last().unwrap_or(&0.0);
    let (hx, hz) = (ax, p.row);
    let neck = d * 0.5 * c.top;
    let top_col = p.floor + s.column_height;

    // ---- the step under it all and the paving of the passages ----
    let step = v2(hx + d * 0.9, hz + d * 0.9);
    let stone = AshlarSpec {
        thick: 0.9,
        course: p.floor,
        length: 1.6,
        edge: 0.02,
        stuff: Stuff::Granite,
    };
    ashlar_box(&mut m, &mut b, step, [0.0, p.floor], &stone);
    // ---- columns ----
    let shapes = column_shapes(
        &mut m,
        &ColumnSpec {
            height: Some(s.column_height),
            ..ColumnSpec::new(Order::Doric, d, st)
        },
    );
    for z in [hz, -hz] {
        for &x in &p.axes {
            let ids = stand_column(
                &mut m,
                &shapes,
                v3(x, p.floor, z),
                if z > 0.0 { 0.0 } else { PI },
                DVec3::ONE,
            );
            press_stack(&mut m, &ids);
        }
    }
    // ---- the walls between the passages, set back behind the columns ----
    let wall = AshlarSpec {
        thick: d * 0.85,
        course: 0.56,
        length: 1.4,
        edge: 0.012,
        stuff: st,
    };
    let back = hz - d * 0.75;
    for (i, &x) in p.axes.iter().enumerate() {
        // the end walls are as wide as a column; the inner ones a little narrower
        let half = if i == 0 || i + 1 == p.axes.len() {
            d * 0.62
        } else {
            d * 0.5
        };
        for side in [-1.0, 1.0] {
            let f = Face::Flat {
                origin: v3(x + side * half, 0.0, 0.0),
                out: DVec3::X * side,
            };
            ashlar(
                &mut m,
                &mut b,
                &f,
                [-back, back],
                [p.floor, top_col],
                &[],
                &AshlarSpec {
                    thick: half,
                    ..wall
                },
            );
        }
        // pilaster faces at the ends of each wall, under the architrave
        for z in [back, -back] {
            m.block(
                v3(x - half - 0.04, p.floor, z - 0.02),
                v3(x + half + 0.04, p.floor + 0.55, z + 0.06),
                0.015,
                st,
            );
            m.block(
                v3(x - half - 0.06, top_col - 0.45, z - 0.02),
                v3(x + half + 0.06, top_col, z + 0.08),
                0.015,
                st,
            );
        }
    }
    // ---- passage paving ----
    let pave = m.shape(cube(v3(0.6, 0.1, 0.45), 0.01), Stuff::Granite);
    for w in p.axes.windows(2) {
        let (x0, x1) = (w[0] + d * 0.5, w[1] - d * 0.5);
        let n = ((x1 - x0) / 1.2).round().max(1.0);
        let k = ((2.0 * back) / 0.9).round().max(1.0);
        for i in 0..n as usize {
            for j in 0..k as usize {
                let x = x0 + (x1 - x0) * (i as f64 + 0.5) / n;
                let z = -back + 2.0 * back * (j as f64 + 0.5) / k;
                m.place(
                    pave,
                    v3(x, p.floor - 0.1, z),
                    bevy_math::DMat3::IDENTITY,
                    v3(
                        (x1 - x0) / n / 1.2 - 0.002,
                        1.0,
                        2.0 * back / k / 0.9 - 0.002,
                    ),
                );
            }
        }
    }

    // ---- entablature with triglyphs over every column, two in the side bays, three in the middle ----
    let up = Run::new(
        vec![
            v3(-hx, top_col, hz),
            v3(hx, top_col, hz),
            v3(hx, top_col, -hz),
            v3(-hx, top_col, -hz),
        ],
        true,
    );
    let mut e = EntablatureSpec {
        order: Order::Doric,
        diameter: d,
        tall: 1.0,
        face: neck,
        back: 1.2,
        stone: 1.9,
        bearings: Vec::new(),
        triglyphs: Vec::new(),
        crown: false,
        stuff: st,
    };
    let tw = e.triglyph_width();
    let mut front = Vec::new();
    for (i, w) in p.axes.windows(2).enumerate() {
        let between = if i == p.axes.len() / 2 - 1 { 3 } else { 2 };
        let t = triglyph_places(&[w[0] + hx, w[1] + hx], neck, tw, between, false);
        for v in t {
            if front.last().is_none_or(|l: &f64| (v - l).abs() > 0.01) {
                front.push(v);
            }
        }
    }
    let (lx, lz) = (2.0 * hx, 2.0 * hz);
    let ends = triglyph_places(&[0.0, lz], neck, tw, 4, false);
    e.triglyphs.extend(front.iter().copied());
    e.triglyphs.extend(
        ends.iter()
            .map(|t| lx + t)
            .filter(|t| *t > lx + 0.01 && *t < lx + lz - 0.01),
    );
    e.triglyphs.extend(front.iter().map(|t| lx + lz + t));
    e.triglyphs.extend(
        ends.iter()
            .map(|t| 2.0 * lx + lz + t)
            .filter(|t| *t > 2.0 * lx + lz + 0.01 && *t < 2.0 * (lx + lz) - 0.01),
    );
    e.bearings = p
        .axes
        .iter()
        .map(|x| x + hx)
        .filter(|a| *a > 0.01 && *a < lx - 0.01)
        .collect();
    e.bearings.extend(
        p.axes
            .iter()
            .map(|x| lx + lz + (hx - x))
            .filter(|a| *a > lx + lz + 0.01 && *a < 2.0 * lx + lz - 0.01),
    );
    entablature(&mut m, &up, &e);
    let cornice = p.cornice_top;
    // coffered ceilings of the passages: beams across, slabs between
    for w in p.axes.windows(2) {
        let (x0, x1) = (w[0] + d * 0.35, w[1] - d * 0.35);
        let n = 4usize;
        for j in 0..=n {
            let z = -back + 2.0 * back * j as f64 / n as f64;
            m.block(
                v3(x0, top_col - 0.32, z - 0.16),
                v3(x1, top_col + 0.6, z + 0.16),
                0.01,
                st,
            );
        }
        m.block(
            v3(x0, top_col + 0.6, -back),
            v3(x1, top_col + 0.95, back),
            0.01,
            st,
        );
    }

    // ---- attic: a plain block over the whole width, stepped up in the middle to the quadriga ----
    let low = cornice + 2.1;
    let attic = AshlarSpec {
        thick: 0.8,
        course: 0.52,
        length: 1.5,
        edge: 0.01,
        stuff: st,
    };
    let ah = v2(hx + neck - 0.06, hz + neck - 0.06);
    let foot = [
        v2(-0.5, 0.0),
        v2(0.16, 0.0),
        v2(0.16, 0.18),
        v2(0.10, 0.22),
        v2(0.04, 0.30),
        v2(0.0, 0.34),
        v2(-0.5, 0.34),
    ];
    band(&mut m, ah, cornice, &foot, 1.6, st);
    ashlar_box(&mut m, &mut b, ah, [cornice + 0.34, low], &attic);
    let mut crown = vec![v2(-0.6, 0.0), v2(0.0, 0.0), v2(0.04, 0.04), v2(0.08, 0.06)];
    crown.extend(quarter(v2(0.10, 0.08), v2(0.24, 0.22), true));
    crown.extend([
        v2(0.28, 0.24),
        v2(0.32, 0.26),
        v2(0.32, 0.36),
        v2(-0.6, 0.36),
    ]);
    band(&mut m, ah, low, &crown, 1.6, st);
    // steps up to the plinth, each set back on all sides
    let tiers = ((s.height - low - 0.36) / 0.42).round().max(1.0) as usize;
    let rise = (s.height - low - 0.36) / tiers as f64;
    let mid = v2(p.axes[4] + d * 0.4, hz - 0.2);
    for i in 0..tiers {
        let k = i as f64;
        let h = v2(mid.x - k * 1.9, mid.y - k * 0.75);
        let y = low + 0.36 + rise * k;
        ashlar_box(
            &mut m,
            &mut b,
            h,
            [y, y + rise - 0.06],
            &AshlarSpec {
                course: rise - 0.06,
                ..attic
            },
        );
        band(
            &mut m,
            h,
            y + rise - 0.06,
            &[
                v2(-0.4, 0.0),
                v2(0.05, 0.0),
                v2(0.07, 0.03),
                v2(0.07, 0.06),
                v2(-0.4, 0.06),
            ],
            1.6,
            st,
        );
    }
    // the relief on both long faces of the attic: a framed field over the three middle passages
    let (ph, py) = (p.axes[4] - d * 0.2, [cornice + 0.62, low - 0.28]);
    for side in [1.0, -1.0] {
        let yaw = if side > 0.0 { 0.0 } else { PI };
        let field = m.shape(soft_box(v3(-ph, py[0], 0.0), v3(ph, py[1], 0.03), 0.01), st);
        m.stand(field, v3(0.0, 0.0, side * ah.y), yaw);
        let strips = [
            (
                v3(-ph - 0.14, py[0] - 0.14, 0.0),
                v3(ph + 0.14, py[0], 0.09),
            ),
            (
                v3(-ph - 0.14, py[1], 0.0),
                v3(ph + 0.14, py[1] + 0.14, 0.09),
            ),
            (v3(-ph - 0.14, py[0], 0.0), v3(-ph, py[1], 0.09)),
            (v3(ph, py[0], 0.0), v3(ph + 0.14, py[1], 0.09)),
        ];
        for (a, c) in strips {
            let sh = m.shape(soft_box(a, c, 0.025), st);
            m.stand(sh, v3(0.0, 0.0, side * ah.y), yaw);
        }
    }
    // plinth of the quadriga
    let q = v2(3.3, 2.2);
    ashlar_box(
        &mut m,
        &mut b,
        q,
        [s.height, s.height + 1.3],
        &AshlarSpec {
            thick: 0.6,
            course: 0.43,
            length: 1.3,
            edge: 0.01,
            stuff: st,
        },
    );
    band(
        &mut m,
        q,
        s.height + 1.3,
        &[
            v2(-0.4, 0.0),
            v2(0.1, 0.0),
            v2(0.1, 0.12),
            v2(0.04, 0.18),
            v2(-0.4, 0.18),
        ],
        1.4,
        st,
    );
    m.bears = false;
    m.block(
        v3(-q.x + 0.4, s.height + 0.02, -q.y + 0.4),
        v3(q.x - 0.4, s.height + 1.28, q.y - 0.4),
        0.0,
        Stuff::Dark,
    );
    m.bears = true;
    // the room inside the attic
    m.storeys.push(Storey {
        outline: rect(ah.x - 0.8, ah.y - 0.8).to_vec(),
        holes: vec![],
        elevation: top_col + 0.95,
        height: low - top_col - 0.95,
    });

    // ---- guard houses: small Doric temples with columns all round, ends to the gate ----
    if s.wings {
        let w = TempleSpec {
            kind: TempleKind::Peripteral,
            order: Order::Doric,
            front: 4,
            flank: 6,
            width: 9.6,
            length: 14.4,
            column_height: 7.0,
            diameter: 0.86,
            contraction: 0.0,
            base: 0.5,
            pitch: 0.26,
            stuff: st,
        };
        let wing = temple(&w)?;
        let half = 62.5 * 0.5 - w.length * 0.5;
        for side in [-1.0, 1.0] {
            merge(
                &mut m,
                &wing,
                v3(side * half, 0.0, 0.0),
                side * FRAC_PI_2,
                1,
            );
        }
        m.storeys.push(Storey {
            outline: rect(1.0, 1.0).to_vec(),
            holes: vec![],
            elevation: 0.0,
            height: 0.0,
        });
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_has_the_published_sizes() {
        let s = GateSpec::default();
        let m = brandenburg_gate(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // 62.5 m with the wings, 20.3 m to the attic plus the quadriga plinth
        assert!((hi.x - lo.x - 62.5).abs() < 1.5, "width {}", hi.x - lo.x);
        assert!(hi.y > s.height && hi.y < s.height + 1.6, "height {}", hi.y);
        let p = s.plan();
        assert_eq!(p.axes.len(), 6);
        assert!((p.axes[3] - p.axes[2] - s.middle - s.diameter).abs() < 1e-9);
        let n = m.boxes().len();
        assert!(n > 2000, "{n} pieces");
    }

    #[test]
    fn gate_without_wings_is_about_eleven_metres_deep() {
        let m = brandenburg_gate(&GateSpec {
            wings: false,
            ..Default::default()
        })
        .unwrap();
        let (lo, hi) = m.bounds().unwrap();
        assert!((hi.z - lo.z - 11.0).abs() < 1.2, "depth {}", hi.z - lo.z);
    }
}

/// Berlin's landmarks, for [`crate::landmark_set::SETS`].
pub const SET: &[crate::landmark_set::Landmark] = &[
    crate::landmark_set::Landmark {
        id: "brandenburg_gate",
        name: "Brandenburg Gate",
        place: "Berlin",
        year: 1791,
        style: "Neoclassical",
        build: || crate::landmark_set::built(brandenburg_gate(&GateSpec::default())),
    },
    crate::landmark_set::Landmark {
        id: "reichstag",
        name: "Reichstag with its glass dome",
        place: "Berlin",
        year: 1999,
        style: "Neo-Renaissance, glass and steel",
        build: || crate::landmark_set::built(crate::city_reichstag::reichstag(&Default::default())),
    },
];
