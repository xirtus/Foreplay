// SPDX-License-Identifier: MPL-2.0
//! The curved colonnades of the Palace of Fine Arts and the low hall behind them
//! (`foreplay-polyamour::fair_palace_colonnade`).
//!
//! Licensed under `MPL-2.0`.
//!
//! After the National Register nomination: on each side of the rotunda the colonnade runs three
//! bays, which are parted and ended by pylons, clusters of Corinthian columns that carry a great
//! planter box with a weeping woman at every corner. The whole pergola is 1,100 ft long
//! (Wikipedia, "Palace of Fine Arts"); the hall behind is 135 ft deep (nomination). Pitch, column
//! height, width of the walk and box sizes are est. from "Palace of Fine Arts 24" (Wikimedia
//! Commons) against the people in it, taken as 1.75 m tall. The number of columns in a bay is est.
//! so that the published length comes out.
//!
//! Everything is drawn about the middle of the arc, which lies east of the lagoon; +Z there points
//! from the middle through the colonnade.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{join, soft_box};
use crate::classical::*;
use crate::classical_column::{ColumnShapes, ColumnSpec, column_shapes, lods, stand_column};
use crate::classical_run::{Run, yaw_of};
use crate::fair_palace_capital;
use crate::fair_palace_figures::{FACE, RIM};
use crate::fair_palace_of_fine_arts::{flat_solid, moulding, mutule, repeat, tint};
use crate::fair_palace_ornament::*;
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Measures of the colonnades in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColonnadeSpec {
    /// Length of the whole pergola along its middle line: 1,100 ft (Wikipedia).
    pub length: f64,
    /// Radius of its middle line and z of the middle of the arc; est.
    pub radius: f64,
    pub centre: f64,
    /// Half the gap behind the rotunda, est.
    pub gap: f64,
    /// Middle to middle of the two rows; est.
    pub walk: f64,
    /// Bays on each side, and columns' spaces in a bay (est.).
    pub bays: u32,
    pub spaces: u32,
    /// Column height with base and capital, and its lower diameter; est.
    pub column: f64,
    pub diameter: f64,
    /// Side of one of the three squares that make the plan of a box, and its height; est.
    pub box_side: f64,
    pub box_height: f64,
}

impl Default for ColonnadeSpec {
    fn default() -> Self {
        Self {
            length: 1100.0 * 0.3048,
            radius: 245.0,
            centre: 215.0,
            gap: 24.0,
            walk: 6.4,
            bays: 3,
            spaces: 8,
            column: 14.0,
            diameter: 1.38,
            box_side: 3.3,
            box_height: 3.85,
        }
    }
}

const ENTABLATURE: f64 = 2.6;

impl ColonnadeSpec {
    /// Angle covered by one pylon, and by one space between columns.
    fn steps(&self) -> [f64; 2] {
        let half = self.length * 0.5 - self.gap;
        // the entablatures run a little into the boxes
        let pylon = self.box_side * 2.0 - 0.1;
        let pitch = (half - pylon * f64::from(self.bays + 1)) / f64::from(self.bays * self.spaces);
        [pylon / self.radius, pitch / self.radius]
    }
    /// Turns (about the middle of the arc, 0 behind the rotunda) of the middles of the pylons on
    /// one side.
    fn pylons(&self) -> Vec<f64> {
        let [p, s] = self.steps();
        (0..=self.bays)
            .map(|i| {
                self.gap / self.radius + p * 0.5 + f64::from(i) * (p + s * f64::from(self.spaces))
            })
            .collect()
    }
    /// How far a place on the ground is from the walk under the colonnade, 0 inside.
    pub fn near(&self, x: f64, z: f64) -> f64 {
        let (dx, dz) = (x, self.centre - z);
        let r = dx.hypot(dz);
        let a = dx.atan2(dz).abs() * self.radius;
        let along = (self.gap - a).max(a - self.length * 0.5).max(0.0);
        ((r - self.radius).abs() - self.walk * 0.5 - 1.2)
            .max(0.0)
            .max(along)
    }
    /// World place of a point at the turn `a`, radius `r`.
    pub fn place(&self, a: f64, r: f64, y: f64) -> DVec3 {
        v3(r * a.sin(), y, self.centre - r * a.cos())
    }
    /// Eyes and targets for pictures: cluster, colonnade, maiden.
    pub fn close_up(&self) -> [DVec3; 6] {
        let p = self.pylons();
        let i = self.radius - self.walk * 0.5;
        let s = self.box_side;
        let n = p.len() - 1;
        let a = p[n];
        let far = a + 21.0 / self.radius;
        [
            self.place(far, i - 21.0, 1.7),
            self.place(a, i, 9.4),
            self.place(p[1] - 9.0 / self.radius, i - 17.0, 1.7),
            self.place(p[1] + 14.0 / self.radius, i + 2.0, 8.6),
            self.place(p[1] - 6.5 / self.radius, i - 12.0, 13.0),
            self.place(p[1] - s * 0.4 / self.radius, i - s * 0.6, self.column + 2.2),
        ]
    }
}

/// Square of one box plan: three squares, the fourth left out where `x > 0, z < 0`.
fn stair(s: f64, g: f64) -> Vec<DVec3> {
    // out is on the right of the line of travel
    let a = s + g;
    vec![
        v3(-a, 0.0, -a),
        v3(-a, 0.0, a),
        v3(a, 0.0, a),
        v3(a, 0.0, -g),
        v3(g, 0.0, -g),
        v3(g, 0.0, -a),
    ]
}

/// The box of a pylon with its women, foot at Y = 0.
fn planter_box(m: &mut BuildingModel, b: &mut Bands, s: f64, h: f64, maiden: Option<u32>) {
    let st = Stuff::Concrete;
    let fret = h * 0.155;
    let rim = h;
    m.bears = true;
    let plan: Vec<DVec2> = stair(s, -0.04).iter().map(|p| v2(p.x, -p.z)).collect();
    m.once(outward(flat_solid(&plan, 0.0, h - 0.75)), st);
    m.bears = false;
    // the line must keep its outside on the right
    let line = |g: f64, y: f64| -> Vec<DVec3> {
        stair(s, g).into_iter().map(|p| p + DVec3::Y * y).collect()
    };
    let run = Run::new(line(0.0, 0.0), true);
    moulding(
        m,
        &run,
        &[
            v2(0.0, 0.0),
            v2(0.05, 0.005),
            v2(0.05, 0.10),
            v2(0.03, 0.11),
            v2(0.03, fret - 0.05),
            v2(0.06, fret - 0.045),
            v2(0.06, fret),
            v2(0.0, fret + 0.02),
        ],
        0.06,
        1.7,
        st,
    );
    // walls over the fret in slabs
    moulding(
        m,
        &run,
        &[
            v2(0.0, fret + 0.02),
            v2(0.0, rim - 0.36),
            v2(0.05, rim - 0.355),
            v2(0.05, rim - 0.26),
            v2(0.02, rim - 0.25),
        ],
        0.25,
        1.7,
        st,
    );
    // the rim: a roll bound with leaves
    let mut p = vec![v2(0.0, rim - 0.26)];
    p.extend(round(0.10, rim - 0.25, rim - 0.01));
    p.push(v2(-0.10, rim - 0.01));
    moulding(m, &run, &p, 0.25, 1.7, st);
    let pts = line(0.0, 0.0);
    let k = pts.len();
    for i in 0..k {
        let (a, z) = (pts[i], pts[(i + 1) % k]);
        let l = a.distance(z);
        let d = (z - a) / l;
        let o = v3(-d.z, 0.0, d.x);
        // rope of leaves on the rim
        let sh = m.shape(
            crate::building_trim::shifted(
                tongue(0.16, 0.20, 0.05, 0.03, 0.0, 1),
                v3(0.0, -0.10, 0.0),
            ),
            st,
        );
        let n = (l / 0.13).round();
        for j in 0..n as usize {
            let q = a + d * (l * (j as f64 + 0.5) / n) + o * 0.105 + DVec3::Y * (rim - 0.13);
            m.place(
                sh,
                q,
                DMat3::from_rotation_y(yaw_of(o)) * DMat3::from_rotation_z(-0.95),
                DVec3::ONE,
            );
        }
        b.lay(
            m,
            Band::Fret,
            a + d * 0.12 + o * 0.03 + DVec3::Y * 0.135,
            z - d * 0.12 + o * 0.03 + DVec3::Y * 0.135,
            o,
            fret - 0.21,
            (fret - 0.21) * 1.12,
            0.0,
            st,
        );
        // framed field between the women: eggs, then a small key, then a sunk plain field
        let edge = 0.74;
        if l - 2.0 * edge < 0.9 {
            continue;
        }
        let (x0, x1, y0, y1) = (edge, l - edge, fret + 0.18, rim - 0.50);
        let frame =
            |m: &mut BuildingModel, b: &mut Bands, g: f64, w: f64, kind: Band, pitch: f64| {
                let (x0, x1, y0, y1) = (x0 + g, x1 - g, y0 + g, y1 - g);
                let c = |x: f64, y: f64| a + d * x + DVec3::Y * y + o * 0.004;
                // four mitred lengths on turned castings
                for (p, q, up) in [
                    (c(x0 + w, y0), c(x1 - w, y0), DVec3::Y),
                    (c(x1, y0), c(x1, y1), -d),
                    (c(x1 - w, y1), c(x0 + w, y1), -DVec3::Y),
                    (c(x0, y1), c(x0, y0), d),
                ] {
                    let l = p.distance(q);
                    let (id, k) = b.length(m, kind, l, w, pitch, st);
                    let x = (q - p) / l;
                    m.place(
                        id,
                        (p + q) * 0.5,
                        DMat3::from_cols(x, up, o),
                        v3(k, 1.0, 1.0),
                    );
                }
            };
        frame(m, b, 0.0, 0.15, Band::Egg, 0.17);
        frame(m, b, 0.30, 0.13, Band::Fret, 0.155);
        let g = 0.52;
        let c = |x: f64, y: f64| a + d * x + DVec3::Y * y;
        let field = m.shape(
            soft_box(
                v3(-(x1 - x0) * 0.5 + g, y0 + g, -0.02),
                v3((x1 - x0) * 0.5 - g, y1 - g, 0.035),
                0.012,
            ),
            st,
        );
        m.place(
            field,
            c((x0 + x1) * 0.5, 0.0),
            DMat3::from_rotation_y(yaw_of(o)),
            DVec3::ONE,
        );
    }
    // a woman at every corner; at the inner corner she stands on her own bracket
    if let Some(id) = maiden {
        let tall = (h - 0.50) / RIM;
        for i in 0..k {
            let (p, q, r) = (pts[(i + k - 1) % k], pts[i], pts[(i + 1) % k]);
            let (u, v) = ((q - p).normalize(), (r - q).normalize());
            let inner = v3(-u.z, 0.0, u.x).dot(v) > 0.0;
            let out = (v3(-u.z, 0.0, u.x) + v3(-v.z, 0.0, v.x)).normalize();
            // she looks into the box
            let stand = if inner { 0.50 } else { FACE * tall };
            let at = q + out * stand + DVec3::Y * 0.50;
            m.place(
                id,
                at,
                DMat3::from_rotation_y(yaw_of(-out)),
                DVec3::splat(tall),
            );
            let br = m.shape(
                outward(turned(
                    &[
                        v2(0.0, -0.44),
                        v2(0.05, -0.43),
                        v2(0.09, -0.38),
                        v2(0.07, -0.34),
                        v2(0.17, -0.26),
                        v2(0.25, -0.14),
                        v2(0.27, -0.07),
                        v2(0.33, -0.05),
                        v2(0.33, 0.02),
                        v2(0.0, 0.02),
                    ],
                    24,
                )),
                st,
            );
            m.place(
                br,
                at + DVec3::Y * -0.02 - out * 0.10,
                DMat3::from_rotation_y(yaw_of(out) + if inner { 0.0 } else { FRAC_PI_4 }),
                v3(0.72, 0.9, 0.72),
            );
        }
    }
}

/// Column shapes with the carved capital in place of the plain one.
pub(crate) fn carved(m: &mut BuildingModel, s: &ColumnSpec, consoles: bool) -> ColumnShapes {
    let mut k = column_shapes(m, s);
    let d = s.diameter;
    let scale = |fine: usize| {
        turned_by(
            fair_palace_capital::capital(consoles, fine),
            DMat3::from_diagonal(DVec3::splat(d)),
            DVec3::ZERO,
        )
    };
    let mut l = lods(scale(2), scale(1), scale(0), [170.0, 55.0]);
    // normals only turn with the mesh, so put their length right again
    for q in &mut l {
        for v in &mut q.mesh.vertices {
            v.normal = DVec3::from(v.normal.map(f64::from))
                .normalize_or(DVec3::Y)
                .as_vec3()
                .to_array();
        }
    }
    let id = m.shape_lods(l, s.stuff);
    if let Some(p) = k.parts.last_mut() {
        p.0 = id;
    }
    k
}

/// One space of one row: column at the start, entablature over the whole space.
fn space(b: &mut Bands, s: &ColonnadeSpec, r: f64, step: f64, column: bool) -> BuildingModel {
    let st = Stuff::Concrete;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    if column {
        let mut spec = ColumnSpec::new(Order::Corinthian, s.diameter, st);
        spec.height = Some(s.column - 0.12);
        let k = carved(&mut m, &spec, true);
        m.tint = tint::OCHRE;
        let ids = stand_column(&mut m, &k, v3(0.0, 0.12, r), 0.0, DVec3::ONE);
        m.pieces[ids[0] as usize].tint = tint::BUFF;
        m.pieces[ids[ids.len() - 1] as usize].tint = tint::BUFF;
        m.tint = tint::BUFF;
        let k = s.diameter * 0.74;
        m.once(soft_box(v3(-k, -0.25, r - k), v3(k, 0.12, r + k), 0.02), st);
    }
    let p = v3(0.0, s.column, r);
    beam(&mut m, b, s, [p, DMat3::from_rotation_y(step) * p]);
    m
}

/// A length of the colonnade's entablature with both its faces: fret, bead roll, plain frieze,
/// brackets, gutter with a scroll and a leaf edge.
fn beam(m: &mut BuildingModel, b: &mut Bands, s: &ColonnadeSpec, ends: [DVec3; 2]) {
    let st = Stuff::Concrete;
    let h = ENTABLATURE;
    let w = s.diameter * 0.40;
    let d = (ends[1] - ends[0]).normalize();
    let o = v3(-d.z, 0.0, d.x);
    for (o, a, z) in [(o, ends[0], ends[1]), (-o, ends[1], ends[0])] {
        let f = (z - a).normalize();
        let run = Run::new(vec![a + o * w, z + o * w], false);
        m.bears = true;
        moulding(
            m,
            &run,
            &[
                v2(0.0, 0.0),
                v2(0.0, h * 0.235),
                v2(0.03, h * 0.24),
                v2(0.05, h * 0.255),
                v2(0.05, h * 0.30),
                v2(0.0, h * 0.305),
                v2(0.0, h * 0.60),
            ],
            w,
            4.8,
            st,
        );
        m.bears = false;
        let g = 0.52;
        let mut p = vec![
            v2(0.0, h * 0.60),
            v2(0.05, h * 0.605),
            v2(0.05, h * 0.645),
            v2(0.02, h * 0.65),
            v2(0.02, h * 0.735),
            v2(g, h * 0.74),
            v2(g, h * 0.80),
        ];
        p.extend(s_curve(
            v2(g + 0.01, h * 0.80),
            v2(g + 0.10, h * 0.925),
            false,
        ));
        p.extend(round(g + 0.12, h * 0.93, h * 0.995));
        p.push(v2(g, h));
        moulding(m, &run, &p, w, 2.4, st);
        let q = |out: f64, y: f64| {
            (
                a + o * (w + out) + DVec3::Y * h * y,
                z + o * (w + out) + DVec3::Y * h * y,
            )
        };
        let (x, y) = q(0.0, 0.035);
        b.lay(m, Band::Fret, x, y, o, h * 0.165, h * 0.185, 0.0, st);
        let (x, y) = q(0.045, 0.258);
        b.lay(m, Band::Bead, x, y, o, h * 0.040, 0.17, 0.0, st);
        let (x, y) = q(g + 0.03, 0.812);
        b.lay(m, Band::Scroll, x, y, o, h * 0.105, 0.62, 0.28, st);
        let (x, y) = q(g + 0.125, 0.935);
        b.lay(m, Band::Leaf, x, y, o, h * 0.055, 0.13, 0.1, st);
        let mu = m.shape(mutule(0.36, h * 0.095, 0.40), st);
        let l = a.distance(z);
        let n = (l / 0.92).round();
        for i in 0..n as usize {
            m.stand(
                mu,
                a + f * (l * (i as f64 + 0.5) / n) + o * (w + 0.02) + DVec3::Y * h * 0.735,
                yaw_of(o),
            );
        }
    }
    m.tint = tint::PALE;
    let r = w + 0.60;
    let q: Vec<DVec2> = [
        ends[0] - o * r,
        ends[1] - o * r,
        ends[1] + o * r,
        ends[0] + o * r,
    ]
    .iter()
    .map(|p| v2(p.x, -p.z))
    .collect();
    m.once(
        outward(flat_solid(&q, ends[0].y + h * 0.97, ends[0].y + h + 0.03)),
        st,
    );
    m.tint = tint::BUFF;
}

/// Pylon of one row, its middle on +Z at the radius `r`; `yaw` turns the notch, which else looks to +X and -Z.
fn pylon(
    b: &mut Bands,
    s: &ColonnadeSpec,
    r: f64,
    yaw: f64,
    maiden: Option<&Vec<crate::building_pieces::PieceLod>>,
) -> BuildingModel {
    let st = Stuff::Concrete;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut part = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let id = maiden.map(|f| part.shape_lods(f.clone(), st));
    planter_box(&mut part, b, s.box_side, s.box_height, id);
    part.pieces
        .iter_mut()
        .for_each(|p| p.m[1][3] += s.column as f32);
    let mut spec = ColumnSpec::new(Order::Corinthian, s.diameter, st);
    spec.height = Some(s.column - 0.12);
    let k = carved(&mut part, &spec, true);
    let e = s.box_side - 0.42;
    for p in [
        v3(-0.42, 0.0, -e),
        v3(e, 0.0, 0.42),
        v3(e, 0.0, e),
        v3(-e, 0.0, e),
        v3(-e, 0.0, -e),
    ] {
        part.tint = tint::OCHRE;
        let ids = stand_column(&mut part, &k, p + DVec3::Y * 0.12, 0.0, DVec3::ONE);
        part.pieces[ids[0] as usize].tint = tint::BUFF;
        part.pieces[ids[ids.len() - 1] as usize].tint = tint::BUFF;
        part.tint = tint::BUFF;
        let q = s.diameter * 0.74;
        part.once(soft_box(p - v3(q, 0.25, q), p + v3(q, 0.12, q), 0.02), st);
    }
    // square pier in the inner corner that carries the fifth woman, with a small moulded cap
    let c = v3(-0.55, 0.0, 0.55);
    let t = 0.95;
    let ys = 9;
    for i in 0..ys {
        let (a, z) = (
            s.column * f64::from(i) / f64::from(ys),
            s.column * f64::from(i + 1) / f64::from(ys),
        );
        part.once(
            plan_solid(&rect(t, t).map(|p| p + v2(c.x, -c.z)), &worn(a, z, 0.008)),
            st,
        );
    }
    let f = v3(0.50, s.column - 0.30, -0.50);
    let cap = |g: f64, y0: f64, y1: f64| {
        soft_box(
            f + v3(-0.42 - g, y0, -0.42 - g),
            f + v3(0.42 + g, y1, 0.42 + g),
            0.02,
        )
    };
    for i in 0..ys {
        let (a, z) = (
            (s.column - 0.30) * f64::from(i) / f64::from(ys),
            (s.column - 0.30) * f64::from(i + 1) / f64::from(ys),
        );
        part.once(
            plan_solid(
                &rect(0.36, 0.36).map(|p| p + v2(f.x, -f.z)),
                &worn(a, z, 0.008),
            ),
            st,
        );
    }
    part.once(cap(0.0, 0.0, 0.16), st);
    part.once(cap(0.10, 0.16, 0.34), st);
    part.once(cap(0.16, 0.34, 0.46), st);
    m.append(&part, v3(0.0, 0.0, r), yaw);
    m
}

/// Builds both colonnades about the middle of their arc. `maiden` holds the levels of detail of
/// the weeping woman; without it the boxes stand empty.
pub fn colonnades(
    s: &ColonnadeSpec,
    maiden: Option<Vec<crate::building_pieces::PieceLod>>,
) -> Result<BuildingModel, ClassicalError> {
    check_size("length of the pergola", s.length, 120.0, 700.0)?;
    check_size("radius of the pergola", s.radius, 60.0, 900.0)?;
    check_size("height of the columns", s.column, 5.0, 30.0)?;
    check_size("diameter of the columns", s.diameter, 0.5, 3.0)?;
    check_size("side of the boxes", s.box_side, 1.8, 8.0)?;
    check_size("width of the walk", s.walk, 3.0, 20.0)?;
    let [p, step] = s.steps();
    check_size(
        "space between columns",
        step * s.radius,
        s.diameter * 1.6,
        s.diameter * 9.0,
    )?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mid = s.pylons();
    for (row, r) in [s.radius - s.walk * 0.5, s.radius + s.walk * 0.5]
        .into_iter()
        .enumerate()
    {
        // the pylons' own columns stand at both ends of a bay, so its first space has none
        let (with, without) = (
            space(&mut Bands::default(), s, r, step, true),
            space(&mut Bands::default(), s, r, step, false),
        );
        let (mut yaws, mut bare) = (vec![], vec![]);
        for start in mid.iter().take(s.bays as usize).map(|a| a + p * 0.5) {
            for k in 0..s.spaces {
                let a = start + step * f64::from(k);
                if k == 0 {
                    bare.push(a)
                } else {
                    yaws.push(a)
                }
                if k + 1 == s.spaces {
                    bare.push(-a - step)
                } else {
                    yaws.push(-a - step)
                }
            }
        }
        repeat(&mut m, &with, yaws.into_iter());
        repeat(&mut m, &without, bare.into_iter());
        // the notch of a box looks away from the walk and away from the rotunda
        for side in [1.0, -1.0] {
            let yaw = match (row, side > 0.0) {
                (0, true) => 0.0,
                (0, false) => FRAC_PI_2,
                (_, true) => -FRAC_PI_2,
                (_, false) => PI,
            };
            let one = pylon(&mut Bands::default(), s, r, yaw, maiden.as_ref());
            repeat(&mut m, &one, mid.iter().map(|a| a * side));
        }
    }
    Ok(m)
}

/// The exhibition hall behind: a plain curved wall with flat pilasters and a low roof. Only its
/// depth of 135 ft (nomination) is published; heights are est. from "Palace of Fine Arts 24".
pub fn hall(s: &ColonnadeSpec) -> BuildingModel {
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let (r0, r1) = (s.radius + 24.0, s.radius + 24.0 + 135.0 * 0.3048);
    let n = 40;
    let half = s.length * 0.5 / s.radius * 0.98;
    let step = 2.0 * half / f64::from(n);
    let mut part = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let q = |r: f64, a: f64| v2(r * a.sin(), -r * a.cos());
    let h = 11.0;
    let slab = |r: f64, t: f64, y0: f64, y1: f64| {
        let e = step * 0.5;
        outward(flat_solid(
            &[q(r, -e), q(r, e), q(r + t, e), q(r + t, -e)],
            y0,
            y1,
        ))
    };
    part.once(slab(r0, 0.5, -0.4, h * 0.70), Stuff::Stucco);
    part.once(slab(r0 - 0.12, 0.6, h * 0.70, h * 0.78), Stuff::Stucco);
    part.once(slab(r0, 0.5, h * 0.78, h), Stuff::Stucco);
    part.once(slab(r0 - 0.35, 0.9, h, h + 0.45), Stuff::Stucco);
    part.once(slab(r1 - 0.5, 0.5, -0.4, h), Stuff::Stucco);
    part.once(
        soft_box(
            v3(-0.55, 0.0, r0 - 0.22),
            v3(0.55, h * 0.70, r0 + 0.1),
            0.02,
        ),
        Stuff::Stucco,
    );
    // roof on trusses, 45 ft in the middle (nomination)
    part.tint = 2.0;
    let mid = (r0 + r1) * 0.5;
    let top = 45.0 * 0.3048;
    let e = step * 0.5;
    let rows: Vec<Vec<DVec3>> = (0..=8)
        .map(|i| {
            let t = f64::from(i) / 8.0;
            let r = r0 + (r1 - r0) * t;
            let y = h + 0.3 + (top - h) * (1.0 - ((r - mid) / (mid - r0)).powi(2));
            [-e, e].map(|a| v3(r * a.sin(), y, r * a.cos())).to_vec()
        })
        .collect();
    let mut s2 = skin(&rows, false);
    let low = turned_by(s2.clone(), DMat3::IDENTITY, -DVec3::Y * 0.2);
    let mut low = low;
    low.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    low.vertices
        .iter_mut()
        .for_each(|v| v.normal = v.normal.map(|x| -x));
    join(&mut s2, &low);
    part.once(s2, Stuff::Stucco);
    part.tint = 0.0;
    let mut ends = BuildingModel {
        bears: true,
        ..Default::default()
    };
    ends.once(outward(prism_wall(r0, r1, h, top)), Stuff::Stucco);
    repeat(&mut m, &ends, [-half, half].into_iter());
    repeat(
        &mut m,
        &part,
        (0..n).map(|i| -half + step * (f64::from(i) + 0.5)),
    );
    m
}

/// End wall of the hall on +Z between two radii, its head following the roof.
fn prism_wall(r0: f64, r1: f64, h: f64, top: f64) -> crate::building_pieces::PieceMesh {
    let mid = (r0 + r1) * 0.5;
    let mut p = vec![v2(r0, -0.4), v2(r1, -0.4)];
    p.extend((0..=12).map(|i| {
        let r = r1 + (r0 - r1) * f64::from(i) / 12.0;
        v2(
            r,
            h + 0.3 + (top - h) * (1.0 - ((r - mid) / (mid - r0)).powi(2)),
        )
    }));
    let rows: Vec<Vec<DVec3>> = [-0.25, 0.25]
        .iter()
        .map(|x| p.iter().map(|p| v3(*x, p.y, p.x)).collect())
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::X));
    join(&mut m, &lid(&rows[1], DVec3::X));
    m
}

/// Everything about the arc, moved to stand round the rotunda.
pub(crate) fn round_the_rotunda(m: &mut BuildingModel, part: &BuildingModel, s: &ColonnadeSpec) {
    // +Z about the arc is west of its middle
    m.append(part, DVec3::Z * s.centre, PI);
}
