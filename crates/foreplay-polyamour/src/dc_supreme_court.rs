// SPDX-License-Identifier: MPL-2.0
//! The United States Supreme Court Building (`foreplay-polyamour::dc_supreme_court`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published facts (Architect of the Capitol; SAH Archipedia "Supreme Court"; Supreme Court
//! exterior brochure; Wikipedia "United States Supreme Court Building"): 385 ft along the main
//! east-west axis, the west front about 300 ft wide (304 ft), four storeys and about 92 ft high;
//! a temple in the middle with a dipteral octastyle portico of sixteen Corinthian columns, a
//! full-storey flight of steps from the plaza flanked by two seated statues, a pediment over the
//! portico and a smaller portico in antis at the east end; lower office wings, E-shaped round
//! four courtyards, with thin unfluted Ionic pilasters; white Vermont marble outside, Georgia
//! marble in the courts; a roof of white glazed tile; bronze doors 17 by 9.5 ft; an entrance
//! plaza 100 ft deep with apsidal ends, two fountains and two 75 ft flagpoles. Column size, the
//! wing heights and window rhythm are read from photographs (columns about 40 ft high).
//! The entrance looks along +Z (west, to the Capitol); Y = 0 is the street.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::lathe;
use crate::classical::{ClassicalError, Order, check_size};
use crate::classical_column::{ColumnSpec, column_shapes, stand_column};
use crate::classical_run::{
    BalustradeSpec, EntablatureSpec, GableSpec, PedimentSpec, Run, balustrade, column_axes,
    entablature, gable_roof, pediment, press_stack,
};
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, ashlar, flight};
use crate::us_stone::*;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::PI;

const FT: f64 = 0.3048;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CourtSpec {
    /// Along the main axis (Z).
    pub length: f64,
    /// Across the west front (X).
    pub width: f64,
    /// Street to the top of the attic over the courtroom.
    pub height: f64,
    /// Width of the temple in the middle.
    pub temple: f64,
    pub column_height: f64,
    pub diameter: f64,
    /// Plaza to the portico floor.
    pub podium: f64,
    pub steps: u32,
    /// Top of the wings' cornice over the plaza.
    pub wing_height: f64,
    /// Upper storeys of the wings over the base storey.
    pub storeys: u32,
    pub stuff: Stuff,
}

impl Default for CourtSpec {
    fn default() -> Self {
        Self {
            length: 385.0 * FT,
            width: 304.0 * FT,
            height: 92.0 * FT,
            temple: 124.0 * FT,
            column_height: 40.0 * FT,
            diameter: 4.0 * FT,
            podium: 20.0 * FT,
            steps: 36,
            wing_height: 64.0 * FT,
            storeys: 3,
            stuff: Stuff::Marble,
        }
    }
}

impl CourtSpec {
    fn check(&self) -> Result<(), ClassicalError> {
        let d = self.diameter;
        check_size("diameter", d, 0.3, 4.0)?;
        check_size("column_height", self.column_height, 8.0 * d, 12.0 * d)?;
        check_size(
            "temple",
            self.temple,
            d * 2.2 * 7.0 + 2.0 * d,
            self.width * 0.6,
        )?;
        check_size("width", self.width, self.temple + 20.0, self.temple * 4.0)?;
        check_size("length", self.length, self.width * 0.6, self.width * 2.5)?;
        check_size("podium", self.podium, 1.5, self.column_height * 0.8)?;
        let cornice =
            self.podium + self.column_height + Order::Corinthian.canon().entablature() * d;
        check_size(
            "wing_height",
            self.wing_height,
            self.podium + 6.0,
            cornice - 1.0,
        )?;
        check_size("height", self.height, cornice + 3.0, cornice + 25.0)
    }
}

/// One wall of ashlar from `origin` along the face, `u` either side, with its openings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wall(
    m: &mut BuildingModel,
    b: &mut Blocks,
    origin: DVec3,
    out: DVec3,
    half: f64,
    y: [f64; 2],
    holes: &[Hole],
    s: &AshlarSpec,
) {
    ashlar(
        m,
        b,
        &Face::Flat { origin, out },
        [-half, half],
        y,
        holes,
        s,
    );
}

/// Windows in bays of `bay` along a face `half` long either side, one row per storey.
pub(crate) fn windows(half: f64, bay: f64, width: f64, rows: &[[f64; 2]]) -> (Vec<Hole>, Vec<f64>) {
    let n = ((2.0 * half) / bay).floor().max(1.0) as usize;
    let bay = 2.0 * half / n as f64;
    let mut holes = Vec::new();
    let mut piers = Vec::new();
    for i in 0..n {
        let c = -half + bay * (i as f64 + 0.5);
        for r in rows {
            holes.push(Hole {
                u: [c - width * 0.5, c + width * 0.5],
                y: *r,
            });
        }
        if i > 0 {
            piers.push(-half + bay * i as f64);
        }
    }
    (holes, piers)
}

/// Dark glass and a bronze frame behind each opening of a face.
pub(crate) fn glaze(m: &mut BuildingModel, origin: DVec3, out: DVec3, holes: &[Hole], depth: f64) {
    let t = DVec3::Y.cross(out); // u runs along t
    m.bears = false;
    for h in holes {
        let a = origin + t * h.u[0] - out * depth;
        let b = origin + t * h.u[1] - out * (depth + 0.06);
        let (lo, hi) = (a.min(b), a.max(b));
        m.block(
            DVec3::new(lo.x, h.y[0], lo.z),
            DVec3::new(hi.x, h.y[1], hi.z),
            0.004,
            Stuff::Glass,
        );
        // mullion and transom
        let c = (a + b) * 0.5;
        let w = 0.05;
        let p0 = c - t * w + out * 0.03;
        let p1 = c + t * w + out * 0.07;
        m.block(
            DVec3::new(p0.x.min(p1.x), h.y[0], p0.z.min(p1.z)),
            DVec3::new(p0.x.max(p1.x), h.y[1], p0.z.max(p1.z)),
            0.004,
            Stuff::Bronze,
        );
        let ym = h.y[0] + (h.y[1] - h.y[0]) * 0.68;
        let q0 = origin + t * h.u[0] - out * (depth - 0.03);
        let q1 = origin + t * h.u[1] - out * (depth - 0.07);
        m.block(
            DVec3::new(q0.x.min(q1.x), ym - w, q0.z.min(q1.z)),
            DVec3::new(q0.x.max(q1.x), ym + w, q0.z.max(q1.z)),
            0.004,
            Stuff::Bronze,
        );
    }
    m.bears = true;
}

/// Thin unfluted pilasters at `piers` along a face, from `y0` to `y1`.
pub(crate) fn pilasters(
    m: &mut BuildingModel,
    origin: DVec3,
    out: DVec3,
    piers: &[f64],
    y: [f64; 2],
    w: f64,
    stuff: Stuff,
) {
    let t = DVec3::Y.cross(out);
    for &u in piers {
        let c = origin + t * u;
        let a = c - t * w * 0.5;
        let b = c + t * w * 0.5 + out * (w * 0.22);
        let (lo, hi) = (a.min(b), a.max(b));
        m.block(
            DVec3::new(lo.x, y[0] + w * 0.35, lo.z),
            DVec3::new(hi.x, y[1] - w * 0.45, hi.z),
            0.01,
            stuff,
        );
        // base and capital, a little wider
        for (y0, y1, g) in [(y[0], y[0] + w * 0.35, 0.12), (y[1] - w * 0.45, y[1], 0.2)] {
            let a = c - t * w * (0.5 + g) - out * 0.002;
            let b = c + t * w * (0.5 + g) + out * (w * (0.22 + g * 0.8));
            let (lo, hi) = (a.min(b), a.max(b));
            m.block(
                DVec3::new(lo.x, y0, lo.z),
                DVec3::new(hi.x, y1, hi.z),
                0.02,
                stuff,
            );
        }
    }
}

/// A plain entablature round a closed or open run, `d` the order's module.
pub(crate) fn crown(
    m: &mut BuildingModel,
    pts: Vec<DVec3>,
    closed: bool,
    order: Order,
    d: f64,
    face: f64,
    stuff: Stuff,
) {
    let run = Run::new(pts, closed);
    let e = EntablatureSpec {
        order,
        diameter: d,
        tall: 1.0,
        face,
        back: face + 0.9 * d,
        stone: 2.4,
        bearings: Vec::new(),
        triglyphs: Vec::new(),
        crown: true,
        stuff,
    };
    entablature(m, &run, &e);
}

/// One E-shaped office wing: outer walls `h` (half sizes) round `c`, two courts inside.
fn wing(m: &mut BuildingModel, b: &mut Blocks, s: &CourtSpec, c: DVec2, h: DVec2, base: f64) {
    let st = s.stuff;
    let k = s.height / (92.0 * FT);
    let top = s.wing_height;
    let ent = Order::Ionic.canon().entablature();
    let dp = 2.4 * k;
    let wall_top = top - ent * dp;
    let story = (wall_top - s.podium) / f64::from(s.storeys);
    let outer = AshlarSpec {
        thick: 0.9 * k,
        course: 0.62 * k,
        length: 2.2 * k,
        edge: 0.012,
        stuff: st,
    };
    let rust = AshlarSpec {
        edge: 0.035,
        ..outer
    };
    let bay = 4.2 * k;
    let win = 1.7 * k;
    let mut upper = Vec::new();
    for i in 0..s.storeys {
        let y0 = s.podium + story * f64::from(i);
        upper.push([y0 + 0.9 * k, y0 + story - 0.75 * k]);
    }
    let low = [[base + 1.0 * k, s.podium - 1.4 * k]];
    let o = DVec3::new(c.x, 0.0, c.y);
    for (f, (face, half)) in rect_faces(h.x, h.y).into_iter().enumerate() {
        let Face::Flat { origin, out } = face else {
            continue;
        };
        let half = if f % 2 == 0 { half } else { half - outer.thick };
        let at = o + origin;
        let (lh, _) = windows(half, bay, win * 0.85, &low);
        wall(m, b, at, out, half, [base, s.podium], &lh, &rust);
        glaze(m, at, out, &lh, rust.thick * 0.6);
        let (uh, piers) = windows(half, bay, win, &upper);
        wall(m, b, at, out, half, [s.podium, wall_top], &uh, &outer);
        glaze(m, at, out, &uh, outer.thick * 0.6);
        pilasters(m, at, out, &piers, [s.podium, wall_top], 0.62 * k, st);
        // a band between the base and the storeys above
        let t = DVec3::Y.cross(out);
        let a = at - t * (half + 0.02) - out * 0.01;
        let bb = at + t * (half + 0.02) + out * 0.28 * k;
        m.block(
            DVec3::new(a.x.min(bb.x), s.podium - 0.32 * k, a.z.min(bb.z)),
            DVec3::new(a.x.max(bb.x), s.podium + 0.02, a.z.max(bb.z)),
            0.02,
            st,
        );
    }
    crown(
        m,
        rect_run(h.x, h.y, wall_top)
            .into_iter()
            .map(|p| p + o)
            .collect(),
        true,
        Order::Ionic,
        dp,
        0.0,
        st,
    );
    // the two courts, walled in Georgia marble, open to the sky
    let court = DVec2::new(h.x - 9.0 * k, h.y * 0.5 - 13.0 * k);
    let inner = AshlarSpec {
        thick: 0.6 * k,
        course: 0.62 * k,
        length: 2.2 * k,
        edge: 0.01,
        stuff: st,
    };
    for side in [-1.0, 1.0] {
        let cz = c.y + side * h.y * 0.5;
        let co = DVec3::new(c.x, 0.0, cz);
        // court walls face inwards
        for (f, (face, half)) in rect_faces(court.x, court.y).into_iter().enumerate() {
            let Face::Flat { origin, out } = face else {
                continue;
            };
            let half = if f % 2 == 0 { half + inner.thick } else { half };
            let at = co + origin + out * inner.thick;
            let (holes, _) = windows(half, bay, win, &upper);
            wall(m, b, at, -out, half, [s.podium, wall_top], &holes, &inner);
        }
        // court floor
        slabs(
            m,
            DVec2::new(c.x - court.x, cz - court.y),
            DVec2::new(c.x + court.x, cz + court.y),
            [s.podium - 0.3, s.podium],
            3.0 * k,
            0.01,
            Stuff::Paving,
        );
        blocks(
            m,
            DVec3::new(c.x - court.x, 0.0, cz - court.y),
            DVec3::new(c.x + court.x, s.podium - 0.3, cz + court.y),
            DVec3::splat(9.0),
            0.01,
            Stuff::Earth,
        );
    }
    // floors and roof: slabs round the courts
    let lo = c - h + outer.thick;
    let hi = c + h - outer.thick;
    let roof = [wall_top - 0.5 * k, wall_top + 0.02];
    // strips: the middle bar, the two ends, and the sides of the courts
    let cz0 = c.y - h.y * 0.5;
    let cz1 = c.y + h.y * 0.5;
    let strips = [
        (DVec2::new(lo.x, lo.y), DVec2::new(hi.x, cz0 - court.y)),
        (
            DVec2::new(lo.x, cz0 + court.y),
            DVec2::new(hi.x, cz1 - court.y),
        ),
        (DVec2::new(lo.x, cz1 + court.y), DVec2::new(hi.x, hi.y)),
        (
            DVec2::new(lo.x, cz0 - court.y),
            DVec2::new(c.x - court.x, cz0 + court.y),
        ),
        (
            DVec2::new(c.x + court.x, cz0 - court.y),
            DVec2::new(hi.x, cz0 + court.y),
        ),
        (
            DVec2::new(lo.x, cz1 - court.y),
            DVec2::new(c.x - court.x, cz1 + court.y),
        ),
        (
            DVec2::new(c.x + court.x, cz1 - court.y),
            DVec2::new(hi.x, cz1 + court.y),
        ),
    ];
    for (a, bb) in strips {
        if bb.x - a.x > 0.5 && bb.y - a.y > 0.5 {
            slabs(m, a, bb, roof, 3.0 * k, 0.01, Stuff::Concrete);
            // the floors behind the windows on concrete columns, office by office
            let mut levels = vec![base, s.podium];
            levels.extend((1..s.storeys).map(|i| s.podium + story * f64::from(i)));
            levels.push(roof[0]);
            frame(
                m,
                a,
                bb,
                &levels,
                0.3 * k,
                7.0 * k,
                0.3 * k,
                0.0,
                Stuff::Concrete,
                true,
                None,
            );
        }
    }
    // a low balustrade on the roof's edge
    let rb = BalustradeSpec::new(1.0 * k, st);
    let run = Run::new(
        rect_run(h.x - 0.4 * k, h.y - 0.4 * k, top)
            .into_iter()
            .map(|p| p + o)
            .collect(),
        true,
    );
    let posts: Vec<f64> = {
        let l = run.length();
        let n = (l / bay).round().max(4.0) as usize;
        (0..n).map(|i| l * i as f64 / n as f64).collect()
    };
    balustrade(m, &run, &posts, &rb);
}

/// The plaza: a terrace 100 ft deep with apsidal ends, a few steps up from the street, paved in
/// circles and squares; fountains in the apses and the two flagpoles.
fn plaza(m: &mut BuildingModel, s: &CourtSpec, front: f64, y: f64) {
    let k = s.height / (92.0 * FT);
    let depth = 100.0 * FT * k;
    let half = s.width * 0.5 * 0.82;
    let r = depth * 0.5;
    let zc = front + r;
    // outline of the stadium shape
    let outline = |grow: f64| -> Vec<DVec2> {
        let mut o = Vec::new();
        let n = 24;
        for i in 0..=n {
            let a = -PI * 0.5 + PI * i as f64 / n as f64;
            o.push(DVec2::new(
                half - r + (r + grow) * a.cos(),
                zc - (r + grow) * a.sin(),
            ));
        }
        for i in 0..=n {
            let a = PI * 0.5 + PI * i as f64 / n as f64;
            o.push(DVec2::new(
                -(half - r) + (r + grow) * a.cos(),
                zc - (r + grow) * a.sin(),
            ));
        }
        o
    };
    // three steps up from the street round the curved front
    let rise = y / 3.0;
    for i in 0..3 {
        let g = 0.42 * k * f64::from(3 - i);
        // each step a course of granite slabs about 3 m square
        fill_cells(
            m,
            &outline(g),
            [
                rise * f64::from(i) - 0.02 * f64::from(u8::from(i == 0)),
                rise * f64::from(i + 1),
            ],
            3.0 * k,
            Stuff::Granite,
        );
    }
    // paving: white squares with grey circles
    let cell = 3.0 * k;
    let disc = lathe(
        &[
            DVec2::new(0.0, 0.0),
            DVec2::new(cell * 0.36, 0.0),
            DVec2::new(cell * 0.36, 0.03),
            DVec2::new(0.0, 0.03),
        ],
        DVec3::ZERO,
        24,
    );
    let disc = m.shape(disc, Stuff::Granite);
    let nx = (half / cell).floor() as i32;
    let nz = (depth / cell).floor() as i32;
    for i in -nx..nx {
        for j in 0..nz {
            let p = DVec2::new(
                (f64::from(i) + 0.5) * cell,
                front + (f64::from(j) + 0.5) * cell,
            );
            let inside = {
                let dx = (p.x.abs() - (half - r)).max(0.0);
                let dz = p.y - zc;
                (dx * dx + dz * dz).sqrt() < r - cell * 0.6
            };
            if inside {
                m.block(
                    DVec3::new(p.x - cell * 0.5 + 0.004, y - 0.01, p.y - cell * 0.5 + 0.004),
                    DVec3::new(
                        p.x + cell * 0.5 - 0.004,
                        y + 0.012,
                        p.y + cell * 0.5 - 0.004,
                    ),
                    0.004,
                    s.stuff,
                );
                if (i + j) % 2 == 0 {
                    m.stand(disc, DVec3::new(p.x, y + 0.002, p.y), 0.0);
                }
            }
        }
    }
    // fountains in the apses: a marble basin and a jet
    for side in [-1.0, 1.0] {
        let c = DVec3::new(side * (half - r * 0.9), y, zc);
        let basin = [
            DVec2::new(0.0, 0.0),
            DVec2::new(5.2 * k, 0.0),
            DVec2::new(5.3 * k, 0.55 * k),
            DVec2::new(5.0 * k, 0.62 * k),
            DVec2::new(4.8 * k, 0.25 * k),
            DVec2::new(0.0, 0.25 * k),
        ];
        m.once(lathe(&basin, c, 64), s.stuff);
        m.once(
            lathe(
                &[
                    DVec2::new(0.0, 0.0),
                    DVec2::new(4.8 * k, 0.0),
                    DVec2::new(4.8 * k, 0.45 * k),
                    DVec2::new(0.0, 0.45 * k),
                ],
                c + DVec3::Y * 0.1,
                48,
            ),
            Stuff::Water,
        );
        let bowl = [
            DVec2::new(0.0, 0.0),
            DVec2::new(0.5 * k, 0.0),
            DVec2::new(0.35 * k, 1.2 * k),
            DVec2::new(1.6 * k, 1.5 * k),
            DVec2::new(1.7 * k, 1.75 * k),
            DVec2::new(0.0, 1.6 * k),
        ];
        m.once(lathe(&bowl, c, 40), s.stuff);
        // flagpole beside the fountain: a tiered bronze base and a tapered pole 75 ft high
        let fp = DVec3::new(side * (half - r * 1.55), y, zc - r * 0.2);
        let tiers: Vec<DVec2> = (0..9)
            .flat_map(|i| {
                let rr = (1.1 - 0.1 * f64::from(i)) * k;
                let y0 = 0.22 * k * f64::from(i);
                [DVec2::new(rr, y0), DVec2::new(rr, y0 + 0.22 * k)]
            })
            .chain([DVec2::new(0.0, 0.22 * k * 9.0)])
            .collect();
        let mut prof = vec![DVec2::ZERO];
        prof.extend(tiers);
        m.once(lathe(&prof, fp, 32), Stuff::Bronze);
        let pole = [
            DVec2::new(0.0, 0.0),
            DVec2::new(0.16 * k, 0.0),
            DVec2::new(0.06 * k, 75.0 * FT * k),
            DVec2::new(0.0, 75.0 * FT * k),
        ];
        m.once(lathe(&pole, fp, 16), Stuff::PaintedSteel);
        m.once(
            lathe(
                &[
                    DVec2::new(0.0, 0.0),
                    DVec2::new(0.22 * k, 0.1),
                    DVec2::new(0.0, 0.5 * k),
                ],
                fp + DVec3::Y * 75.0 * FT * k,
                16,
            ),
            Stuff::Gilt,
        );
    }
}

/// Builds it. Errors if the sizes do not fit together.
pub fn supreme_court(s: &CourtSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut b = Blocks::default();
    let st = s.stuff;
    let k = s.height / (92.0 * FT);
    let d = s.diameter;
    let y0 = 0.45 * k; // the plaza over the street
    let half_l = s.length * 0.5;

    // ---- the temple in the middle: body, portico, pediments, roof, attic ----
    let hx = s.temple * 0.5;
    let portico = 6.4 * d;
    let zf = half_l - 0.6 * d; // axis of the front row
    let zi = zf - 3.1 * d; // axis of the inner row
    let zt = zf - portico + 0.5 * d; // front wall of the body
    let zb = -half_l + 2.0 * d; // back wall
    let col = ColumnSpec {
        order: Order::Corinthian,
        diameter: d,
        height: Some(s.column_height),
        fluted: true,
        swag: false,
        stuff: st,
    };
    let shapes = column_shapes(&mut m, &col);
    let h = shapes.height;
    let neck = shapes.neck;
    let ent = Order::Corinthian.canon().entablature() * d;
    let cornice = s.podium + h + ent;
    let ax = column_axes(8, 2.0 * (hx - 0.9 * d), 0.0);
    let x0 = -(hx - 0.9 * d);

    // podium under the temple and its portico
    let body = AshlarSpec {
        thick: 1.2 * k,
        course: 0.62 * k,
        length: 2.4 * k,
        edge: 0.012,
        stuff: st,
    };
    let pod = AshlarSpec { edge: 0.03, ..body };
    let ph = DVec2::new(hx, (zf + 1.1 * d - zb) * 0.5);
    let pc = (zf + 1.1 * d + zb) * 0.5;
    let none: [Vec<Hole>; 4] = Default::default();
    {
        let mut p = BuildingModel {
            bears: true,
            ..Default::default()
        };
        let mut holes = none.clone();
        holes[0].push(Hole {
            u: [-hx + 3.0 * k, hx - 3.0 * k],
            y: [y0, s.podium + 0.1],
        });
        rect_walls(&mut p, &mut b, ph, [y0, s.podium - 0.5 * k], &holes, &pod);
        m.append(&p, DVec3::new(0.0, 0.0, pc), 0.0);
    }
    slabs(
        &mut m,
        DVec2::new(-hx, zt),
        DVec2::new(hx, zf + 1.1 * d),
        [s.podium - 0.5 * k, s.podium],
        2.0 * k,
        0.006,
        st,
    );
    // the fill carries the podium floor
    blocks(
        &mut m,
        DVec3::new(-hx + 1.3, y0, zb + 1.3),
        DVec3::new(hx - 1.3, s.podium - 0.5 * k, zt),
        DVec3::splat(9.0),
        0.01,
        Stuff::Concrete,
    );
    m.bears = true;

    // the great flight from the plaza to the portico, between the statues' blocks
    let flight_w = 2.0 * hx - 12.0 * k;
    let tread = 0.40 * k;
    let foot_z = zf + 1.1 * d + tread * f64::from(s.steps - 1);
    flight(
        &mut m,
        DVec3::new(0.0, s.podium, zf + 1.1 * d),
        flight_w,
        s.podium - y0,
        s.steps,
        tread,
        st,
    );
    for side in [-1.0, 1.0] {
        let x = side * (flight_w * 0.5 + 3.0 * k);
        // cheek block rising with the stair, then the statue's pedestal at its foot
        m.block(
            DVec3::new(x - 3.0 * k, y0, zf + 1.1 * d),
            DVec3::new(x + 3.0 * k, s.podium + 1.0 * k, foot_z - 6.0 * k),
            0.03,
            st,
        );
        m.block(
            DVec3::new(x - 3.2 * k, y0, foot_z - 6.0 * k),
            DVec3::new(x + 3.2 * k, y0 + 2.4 * k, foot_z + 0.4 * k),
            0.03,
            st,
        );
        m.block(
            DVec3::new(x - 3.4 * k, y0 + 2.4 * k, foot_z - 6.2 * k),
            DVec3::new(x + 3.4 * k, y0 + 2.7 * k, foot_z + 0.6 * k),
            0.03,
            st,
        );
    }

    // columns: the front row of eight on its own entablature, the inner row of eight behind
    let floor = s.podium;
    for z in [zf, zi] {
        for a in &ax {
            let ids = stand_column(
                &mut m,
                &shapes,
                DVec3::new(x0 + a, floor, z),
                0.0,
                DVec3::ONE,
            );
            press_stack(&mut m, &ids);
        }
    }
    // entablature: round the portico and the body as one closed run on the front row's line
    let run_pts = vec![
        DVec3::new(-(hx - 0.9 * d), floor + h, zf),
        DVec3::new(hx - 0.9 * d, floor + h, zf),
        DVec3::new(hx - 0.9 * d, floor + h, zb + 0.9 * d),
        DVec3::new(-(hx - 0.9 * d), floor + h, zb + 0.9 * d),
    ];
    crown(&mut m, run_pts, true, Order::Corinthian, d, neck, st);
    // beams over the inner row and the portico's ceiling of coffered slabs
    m.block(
        DVec3::new(x0 - 0.5 * d, floor + h, zi - 0.5 * d),
        DVec3::new(-x0 + 0.5 * d, floor + h + 0.8 * ent, zi + 0.5 * d),
        0.01,
        st,
    );
    slabs(
        &mut m,
        DVec2::new(x0, zt),
        DVec2::new(-x0, zf),
        [floor + h + 0.8 * ent, cornice - 0.3],
        2.6 * k,
        0.01,
        st,
    );

    // body walls: the bronze doors at the front, windows high in the sides over the wings' roofs
    let bodyh = DVec2::new(hx - 0.9 * d - neck - 0.05, (zt - zb) * 0.5);
    let bc = (zt + zb) * 0.5;
    {
        let mut p = BuildingModel {
            bears: true,
            ..Default::default()
        };
        let door_w = 9.5 * FT * k;
        let door_h = 17.0 * FT * k;
        let mut holes = none.clone();
        let surround = 1.4 * k;
        holes[0].push(Hole {
            u: [-door_w * 0.5 - surround, door_w * 0.5 + surround],
            y: [floor, floor + door_h + surround],
        });
        holes[2].push(Hole {
            u: [-door_w * 0.5 - surround, door_w * 0.5 + surround],
            y: [floor, floor + door_h + surround],
        });
        rect_walls(&mut p, &mut b, bodyh, [floor, floor + h], &holes, &body);
        m.append(&p, DVec3::new(0.0, 0.0, bc), 0.0);
        // the doors in their frames
        for (z, n) in [(zt, 1.0), (zb, -1.0)] {
            m.block(
                DVec3::new(-door_w * 0.5 - surround, floor, z - n * 0.3),
                DVec3::new(-door_w * 0.5, floor + door_h + surround, z + n * 0.2),
                0.02,
                st,
            );
            m.block(
                DVec3::new(door_w * 0.5, floor, z - n * 0.3),
                DVec3::new(
                    door_w * 0.5 + surround,
                    floor + door_h + surround,
                    z + n * 0.2,
                ),
                0.02,
                st,
            );
            m.block(
                DVec3::new(-door_w * 0.5, floor + door_h, z - n * 0.3),
                DVec3::new(door_w * 0.5, floor + door_h + surround, z + n * 0.2),
                0.02,
                st,
            );
            for side in [-1.0, 1.0] {
                let (a, bb) = (side * 0.004, side * door_w * 0.5);
                // door leaves hang on their hinges
                m.bears = false;
                m.block(
                    DVec3::new(a.min(bb), floor, z - n * 0.5 - 0.15),
                    DVec3::new(a.max(bb), floor + door_h, z - n * 0.5 + 0.15),
                    0.01,
                    Stuff::Bronze,
                );
                m.bears = true;
            }
        }
    }
    // the courtroom's ceiling deck at the cornice, on columns, carries the attic and the roof
    frame(
        &mut m,
        DVec2::new(-bodyh.x + body.thick, bc - bodyh.y + body.thick),
        DVec2::new(bodyh.x - body.thick, bc + bodyh.y - body.thick),
        &[floor, cornice],
        0.5 * k,
        8.0 * k,
        0.4 * k,
        floor - 0.5 * k,
        Stuff::Concrete,
        true,
        None,
    );
    // pilasters along the body's sides under the entablature
    for side in [-1.0, 1.0] {
        let n = ((zt - zb) / (2.6 * d)).round().max(2.0) as usize;
        let piers: Vec<f64> = (1..n)
            .map(|i| -(zt - zb) * 0.5 + (zt - zb) * i as f64 / n as f64)
            .collect();
        pilasters(
            &mut m,
            DVec3::new(side * bodyh.x, 0.0, bc),
            DVec3::new(side, 0.0, 0.0),
            &piers,
            [floor, floor + h],
            0.9 * d,
            st,
        );
    }

    // EQUAL JUSTICE UNDER LAW across the frieze of the portico
    {
        let c = Order::Corinthian.canon();
        let y = floor + h + c.architrave * d + c.frieze * d * 0.5;
        let cap = c.frieze * d * 0.62;
        let at = DVec3::new(0.0, y - cap * 0.5, zf + neck + 0.003);
        m.once(
            crate::us_letters::cut_line(
                "EQUAL JUSTICE UNDER LAW",
                at,
                DVec3::Z,
                DVec3::X,
                cap,
                cap * 0.04,
            ),
            Stuff::Lead,
        );
    }
    // pediments at both ends
    let front_ped = PedimentSpec {
        order: Order::Corinthian,
        diameter: d,
        half: hx - 0.9 * d + neck,
        pitch: 0.24,
        front: zf + neck - 0.02,
        foot: cornice,
        back: 0.7,
        stone: 1.9,
        stuff: st,
    };
    pediment(&mut m, &front_ped);
    let mut back = BuildingModel {
        bears: true,
        ..Default::default()
    };
    pediment(
        &mut back,
        &PedimentSpec {
            front: -(zb + 0.9 * d) + neck - 0.02,
            ..front_ped
        },
    );
    m.append(&back, DVec3::ZERO, PI);
    let out = (Order::Corinthian.canon().projection - 0.08) * d;
    gable_roof(
        &mut m,
        &GableSpec {
            half: hx - 0.9 * d + neck + out - 0.02,
            eaves: cornice,
            pitch: 0.24,
            from: zb + 0.9 * d - neck + 0.15,
            to: zf + neck - 0.15,
            tile: DVec2::new(1.25, 1.6),
            thick: 0.04,
            antefixes: false,
            stuff: Stuff::GlazedTile,
        },
    );
    // the attic over the courtroom rises behind the pediment to the full height
    let attic_c = zt - (zt - zb) * 0.42;
    let ah = DVec2::new(hx * 0.82, (zt - zb) * 0.22);
    {
        let mut p = BuildingModel {
            bears: true,
            ..Default::default()
        };
        let ent_a = Order::Ionic.canon().entablature() * 2.0 * k;
        rect_walls(
            &mut p,
            &mut b,
            ah,
            [cornice - 1.0, s.height - ent_a],
            &none,
            &body,
        );
        crown(
            &mut p,
            rect_run(ah.x, ah.y, s.height - ent_a),
            true,
            Order::Ionic,
            2.0 * k,
            0.0,
            st,
        );
        slabs(
            &mut p,
            -ah,
            ah,
            [s.height - ent_a - 0.6, s.height - ent_a],
            3.0 * k,
            0.01,
            Stuff::Concrete,
        );
        m.append(&p, DVec3::new(0.0, 0.0, attic_c), 0.0);
    }

    // ---- the office wings ----
    let wx0 = hx + 0.4 * k;
    let wh = DVec2::new(
        (s.width * 0.5 - wx0) * 0.5,
        (s.length - 30.0 * FT * k) * 0.5,
    );
    // set back 30 ft from the front of the temple's podium
    let cz = -15.0 * FT * k;
    for side in [-1.0, 1.0] {
        wing(
            &mut m,
            &mut b,
            s,
            DVec2::new(side * (wx0 + wh.x), cz),
            wh,
            y0,
        );
    }

    // ---- the plaza ----
    plaza(&mut m, s, foot_z + 0.6 * k, y0);
    seal_model(&mut m);
    // the ground floor in the podium, the wings' office floors, the temple's attic over them
    let wall_top = s.wing_height - Order::Ionic.canon().entablature() * 2.4 * k;
    let story = (wall_top - s.podium) / f64::from(s.storeys);
    let mut levels = vec![y0, s.podium];
    levels.extend((1..=s.storeys).map(|i| s.podium + story * f64::from(i)));
    storeys(&mut m, &levels);
    Ok(m)
}

#[cfg(test)]
mod probe {
    #[test]
    #[ignore]
    fn where_things_are() {
        let m = super::supreme_court(&super::CourtSpec::default()).unwrap();
        println!("bounds {:?}", m.bounds());
        let mut by: std::collections::BTreeMap<String, usize> = Default::default();
        for b in m.boxes() {
            *by.entry(format!("{:?}", b.stuff)).or_default() += 1;
            if b.center.y > 40.0 || b.half.max_element() > 30.0 {
                println!("high/big {:?} {:?} {:?}", b.stuff, b.center, b.half);
            }
        }
        println!("{by:?}");
    }
}
