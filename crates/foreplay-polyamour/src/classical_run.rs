// SPDX-License-Identifier: MPL-2.0
//! Entablatures, colonnades, pediments, balustrades and tiled gables along a line
//! (`foreplay-polyamour::classical_run`).
//!
//! Licensed under `MPL-2.0`.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, plate, shifted, soft_box};
use crate::classical::*;
use crate::classical_column::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::PI;

/// A line in plan that mouldings and columns follow, anticlockwise round a building seen from
/// above. Curves are many short pieces; turns over 30 degrees count as corners.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pts: Vec<DVec3>,
    cum: Vec<f64>,
    pub closed: bool,
}

/// Part of a [`Run`] between two corners or ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stretch {
    pub from: f64,
    pub to: f64,
    /// 1 where the line turns round an outside corner, -1 for an inside one, 0 at an open end.
    pub turns: [f64; 2],
}

impl Run {
    pub fn new(pts: Vec<DVec3>, closed: bool) -> Self {
        let mut cum = vec![0.0];
        let n = pts.len();
        for i in 0..if closed { n } else { n.saturating_sub(1) } {
            cum.push(cum[i] + pts[i].distance(pts[(i + 1) % n]));
        }
        Self { pts, cum, closed }
    }
    /// The corner points.
    pub fn points(&self) -> &[DVec3] {
        &self.pts
    }
    pub fn length(&self) -> f64 {
        self.cum.last().copied().unwrap_or(0.0)
    }
    fn segs(&self) -> usize {
        self.cum.len() - 1
    }
    fn out_of(&self, i: usize) -> DVec3 {
        let n = self.pts.len();
        (self.pts[(i + 1) % n] - self.pts[i % n])
            .cross(DVec3::Y)
            .normalize_or(DVec3::Z)
    }
    fn seg_at(&self, s: f64) -> usize {
        self.cum
            .partition_point(|c| *c <= s + 1e-9)
            .clamp(1, self.segs())
            - 1
    }
    /// Position and outward normal at the length `s`.
    pub fn at(&self, s: f64) -> (DVec3, DVec3) {
        let s = if self.closed {
            s.rem_euclid(self.length())
        } else {
            s
        };
        let i = self.seg_at(s);
        let o = self.out_of(i);
        (self.pts[i] + DVec3::Y.cross(o) * (s - self.cum[i]), o)
    }
    /// Station of the place on the run closest to `p` in plan.
    pub fn nearest(&self, p: DVec3) -> f64 {
        let n = self.pts.len();
        (0..self.segs())
            .map(|i| {
                let (a, b) = (self.pts[i], self.pts[(i + 1) % n]);
                let d = v3(b.x - a.x, 0.0, b.z - a.z);
                let t = (v3(p.x - a.x, 0.0, p.z - a.z).dot(d) / d.length_squared().max(1e-12))
                    .clamp(0.0, 1.0);
                let q = a.lerp(b, t);
                (
                    (q.x - p.x).hypot(q.z - p.z),
                    self.cum[i] + t * (self.cum[i + 1] - self.cum[i]),
                )
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0.0, |r| r.1)
    }
    /// Length at which the run passes each of its points.
    pub fn station(&self, i: usize) -> f64 {
        self.cum[i]
    }
    fn turn(&self, i: usize) -> f64 {
        let n = self.segs();
        let (a, b) = (self.out_of((i + n - 1) % n), self.out_of(i));
        if a.dot(b) > 0.866 {
            0.0
        } else {
            a.cross(b).y.signum()
        }
    }
    /// Pieces between corners, in order.
    pub fn stretches(&self) -> Vec<Stretch> {
        let n = self.segs();
        let cs: Vec<usize> = (usize::from(!self.closed)..n)
            .filter(|&i| self.turn(i) != 0.0)
            .collect();
        let mut out = Vec::new();
        if self.closed {
            for (k, &i) in cs.iter().enumerate() {
                let j = cs[(k + 1) % cs.len()];
                let to = if k + 1 == cs.len() {
                    self.cum[j] + self.length()
                } else {
                    self.cum[j]
                };
                out.push(Stretch {
                    from: self.cum[i],
                    to,
                    turns: [self.turn(i), self.turn(j)],
                });
            }
            if cs.is_empty() {
                out.push(Stretch {
                    from: 0.0,
                    to: self.length(),
                    turns: [0.0; 2],
                });
            }
        } else {
            let mut last = (0.0, 0.0);
            for &i in &cs {
                out.push(Stretch {
                    from: last.0,
                    to: self.cum[i],
                    turns: [last.1, self.turn(i)],
                });
                last = (self.cum[i], self.turn(i));
            }
            out.push(Stretch {
                from: last.0,
                to: self.length(),
                turns: [last.1, 0.0],
            });
        }
        out
    }
    /// Frames to run a moulding from `a` to `b` (which may pass the start of a closed run).
    pub fn frames(&self, a: f64, b: f64) -> Vec<Frame> {
        let f = |at: DVec3, out: DVec3| Frame {
            at,
            out,
            up: DVec3::Y,
        };
        let (p, o) = self.at(a + 1e-7);
        let mut v = vec![f(p, o)];
        let n = self.segs();
        for lap in 0..2 {
            for i in 0..n {
                let s = self.cum[i] + lap as f64 * self.length();
                if s > a + 1e-6 && s < b - 1e-6 && (self.closed || (lap == 0 && i > 0)) {
                    let (na, nb) = (self.out_of((i + n - 1) % n), self.out_of(i));
                    v.push(f(self.pts[i], (na + nb) / (1.0 + na.dot(nb)).max(0.15)));
                }
            }
        }
        let (p, o) = self.at(b - 1e-7);
        v.push(f(p, o));
        v
    }
    /// Cuts the run into stones of about `size`, whole round the corners. `cuts` overrides where.
    pub fn stones(&self, size: f64, cuts: &[f64]) -> Vec<(f64, f64)> {
        let mut j: Vec<f64> = Vec::new();
        if cuts.is_empty() {
            for s in self.stretches() {
                let l = s.to - s.from;
                let n = (l / size).round().max(1.0);
                j.extend((0..n as usize).map(|i| s.from + (i as f64 + 0.5) * l / n));
            }
        } else {
            j.extend_from_slice(cuts);
        }
        j.sort_by(f64::total_cmp);
        if self.closed {
            let l = self.length();
            (0..j.len())
                .map(|i| (j[i], if i + 1 < j.len() { j[i + 1] } else { j[0] + l }))
                .collect()
        } else {
            let mut all = vec![0.0];
            all.extend(
                j.into_iter()
                    .filter(|c| *c > 0.05 && *c < self.length() - 0.05),
            );
            all.push(self.length());
            all.windows(2).map(|w| (w[0], w[1])).collect()
        }
    }
    /// Evenly spaced places near `pitch` apart on a line `out` in front of the run, with the pitch.
    pub fn spread(&self, pitch: f64, out: f64) -> Vec<(DVec3, DVec3, f64)> {
        let mut v = Vec::new();
        for s in self.stretches() {
            let (e0, e1) = (s.turns[0] * out, s.turns[1] * out);
            let l = s.to - s.from + e0 + e1;
            let n = (l / pitch).round().max(1.0);
            for i in 0..n as usize {
                let t = s.from - e0 + (i as f64 + 0.5) * l / n;
                let k = t.clamp(s.from + 1e-6, s.to - 1e-6);
                let (p, o) = self.at(k);
                v.push((p + o * out + DVec3::Y.cross(o) * (t - k), o, l / n));
            }
        }
        v
    }
}

pub(crate) fn yaw_of(out: DVec3) -> f64 {
    out.x.atan2(out.z)
}

/// Which ornaments an entablature carries, and its stones.
#[derive(Clone, Debug, PartialEq)]
pub struct EntablatureSpec {
    pub order: Order,
    /// Lower column diameter.
    pub diameter: f64,
    /// Stretches the canon's height.
    pub tall: f64,
    /// Frieze face in front of the run: the neck radius of the columns.
    pub face: f64,
    /// Back of the stones behind the run.
    pub back: f64,
    /// Length of the stones.
    pub stone: f64,
    /// Joints of the architrave, over the columns; empty for even stones.
    pub bearings: Vec<f64>,
    /// Middles of the triglyphs along the run.
    pub triglyphs: Vec<f64>,
    /// Leaves the crowning gutter moulding off where a pediment stands on the cornice.
    pub crown: bool,
    pub stuff: Stuff,
}

impl EntablatureSpec {
    pub fn height(&self) -> f64 {
        self.order.canon().entablature() * self.diameter * self.tall
    }
    pub fn projection(&self) -> f64 {
        self.order.canon().projection * self.diameter
    }
    pub fn triglyph_width(&self) -> f64 {
        if self.order == Order::GreekDoric {
            0.845 / 1.905 * self.diameter
        } else {
            0.5 * self.diameter
        }
    }
}

struct Cornice {
    front: Vec<DVec2>,
    /// Out, up from and up to of the dentil and modillion bands.
    dentils: Option<[f64; 3]>,
    modillions: Option<[f64; 4]>,
}

fn cornice(order: Order, crown: bool) -> Cornice {
    let c = order.canon();
    let (h, p) = (c.cornice, c.projection);
    let mut f: Vec<DVec2> = Vec::new();
    let (mut dentils, mut modillions) = (None, None);
    let corona = |f: &mut Vec<DVec2>, x0: f64, y: f64| {
        // soffit with a drip, corona, small reversed cyma, crowning cyma
        let l = h - y;
        let xc = p * 0.76;
        f.extend([
            v2(x0, y),
            v2(xc - 0.05, y),
            v2(xc - 0.05, y + 0.012),
            v2(xc - 0.03, y + 0.012),
            v2(xc - 0.03, y - 0.004),
            v2(xc, y - 0.004),
        ]);
        f.push(v2(xc, y + l * 0.40));
        f.extend(s_curve(
            v2(xc, y + l * 0.40),
            v2(xc + 0.035, y + l * 0.52),
            true,
        ));
        f.push(v2(xc + 0.04, y + l * 0.55));
        if crown {
            f.extend(s_curve(
                v2(xc + 0.04, y + l * 0.55),
                v2(p, y + l * 0.90),
                false,
            ));
            f.push(v2(p, h));
        } else {
            f.extend([v2(xc + 0.04, h)]);
        }
    };
    match order {
        Order::Tuscan => {
            f.push(v2(0.0, 0.0));
            f.extend(s_curve(v2(0.02, 0.02), v2(0.16, 0.20), true));
            f.push(v2(0.17, 0.22));
            corona(&mut f, 0.17, 0.235);
        }
        Order::GreekDoric => {
            f.extend([
                v2(0.0, 0.0),
                v2(0.022, 0.0),
                v2(0.022, 0.045),
                v2(0.0, 0.05),
                v2(0.0, 0.085),
                v2(p - 0.02, 0.055),
                v2(p - 0.02, 0.045),
                v2(p, 0.045),
                v2(p, 0.225),
            ]);
            f.extend(quarter(v2(p, 0.225), v2(p + 0.028, 0.265), true));
            f.push(v2(p + 0.02, h));
        }
        Order::Doric => {
            f.push(v2(0.0, 0.0));
            f.extend([v2(0.03, 0.0), v2(0.03, 0.05)]);
            f.extend(s_curve(v2(0.03, 0.05), v2(0.08, 0.11), true));
            f.extend([v2(0.09, 0.115), v2(0.09, 0.225)]);
            dentils = Some([0.09, 0.125, 0.215]);
            f.extend(quarter(v2(0.17, 0.23), v2(0.22, 0.27), true));
            corona(&mut f, 0.22, 0.30);
        }
        Order::Ionic => {
            f.push(v2(0.0, 0.0));
            f.extend(s_curve(v2(0.01, 0.005), v2(0.075, 0.095), true));
            f.extend([v2(0.085, 0.10), v2(0.085, 0.285)]);
            dentils = Some([0.085, 0.115, 0.268]);
            f.extend([v2(0.20, 0.288), v2(0.20, 0.30)]);
            f.extend(quarter(v2(0.20, 0.30), v2(0.275, 0.375), true));
            corona(&mut f, 0.275, 0.39);
        }
        Order::Corinthian | Order::Composite => {
            f.push(v2(0.0, 0.0));
            f.extend(s_curve(v2(0.01, 0.005), v2(0.07, 0.08), true));
            f.extend([v2(0.08, 0.085), v2(0.08, 0.225)]);
            dentils = Some([0.08, 0.095, 0.21]);
            f.extend([v2(0.17, 0.228), v2(0.17, 0.238)]);
            f.extend(quarter(v2(0.17, 0.238), v2(0.235, 0.30), true));
            f.extend([v2(0.25, 0.305), v2(0.25, 0.485)]);
            modillions = Some([0.25, 0.335, 0.480, p * 0.70]);
            corona(&mut f, 0.27, 0.49);
        }
    }
    Cornice {
        front: f,
        dentils,
        modillions,
    }
}

fn architrave(order: Order) -> Vec<DVec2> {
    let a = order.canon().architrave;
    match order {
        Order::Tuscan => vec![v2(0.0, 0.0), v2(0.0, 0.41), v2(0.045, 0.415), v2(0.045, a)],
        Order::Doric | Order::GreekDoric => vec![
            v2(0.0, 0.0),
            v2(0.0, a - 0.068),
            v2(0.040, a - 0.068),
            v2(0.040, a),
        ],
        _ => {
            let k = a / 0.625;
            let mut f = vec![
                v2(0.0, 0.0),
                v2(0.0, 0.145),
                v2(0.018, 0.15),
                v2(0.018, 0.325),
                v2(0.038, 0.33),
                v2(0.038, 0.52),
            ];
            f.extend(s_curve(v2(0.042, 0.522), v2(0.092, 0.588), true));
            f.extend([v2(0.10, 0.590), v2(0.10, 0.625)]);
            f.into_iter().map(|p| v2(p.x, p.y * k)).collect()
        }
    }
}

/// Closes a front into a stone reaching back to `-back`; scales from diameters to metres.
fn stone_profile(front: &[DVec2], d: f64, tall: f64, face: f64, back: f64) -> Vec<DVec2> {
    let mut p: Vec<DVec2> = front
        .iter()
        .map(|q| v2(q.x * d + face, q.y * d * tall))
        .collect();
    p = soften(&p, 0.006);
    let (a, b) = (p[0].y, p[p.len() - 1].y);
    p.insert(0, v2(-back, a));
    p.push(v2(-back, b));
    p
}

/// Bracket under a corona: scrolled underside, standing out from Z = 0, top at Y = 0.
pub fn modillion(w: f64, h: f64, d: f64) -> PieceMesh {
    let mut p = vec![v2(0.0, -h), v2(0.10 * d, -h)];
    p.extend((1..=10).map(|i| {
        let t = f64::from(i) / 10.0;
        v2(
            d * (0.10 + 0.90 * t),
            -h * (1.0 - 0.42 * t) + h * 0.13 * (2.0 * PI * t).sin(),
        )
    }));
    p.extend([
        v2(d, -0.16 * h),
        v2(d * 1.05, -0.14 * h),
        v2(d * 1.05, 0.0),
        v2(0.0, 0.0),
    ]);
    let f = |x: f64| Frame {
        at: v3(x, 0.0, 0.0),
        out: DVec3::Z,
        up: DVec3::Y,
    };
    run_profile(&p, &[f(-w * 0.5), f(w * 0.5)], false)
}

/// Triglyph with two whole and two half grooves, `w` by `h`, standing out by `t` from Z = 0.
pub fn triglyph(w: f64, h: f64, t: f64) -> PieceMesh {
    let u = w / 12.0;
    let g = t.min(u) * 0.95;
    let plan = |g: f64| -> Vec<(f64, f64)> {
        vec![
            (-6.0, -g),
            (-5.0, 0.0),
            (-3.0, 0.0),
            (-2.0, -g),
            (-1.0, 0.0),
            (1.0, 0.0),
            (2.0, -g),
            (3.0, 0.0),
            (5.0, 0.0),
            (6.0, -g),
        ]
    };
    let row = |g: f64, y: f64, more: f64| -> Vec<DVec3> {
        let mut r = vec![v3(-w * 0.5, y, -0.02)];
        r.extend(plan(g).into_iter().map(|(x, z)| v3(x * u, y, t + z + more)));
        r.push(v3(w * 0.5, y, -0.02));
        r
    };
    let rows = [
        row(g, 0.0, 0.0),
        row(g, h * 0.83, 0.0),
        row(0.0, h * 0.855, 0.0),
        row(0.0, h * 0.86, 0.012),
        row(0.0, h, 0.012),
    ];
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[4], DVec3::Y));
    m
}

fn drop_cone(r: f64, h: f64, at: DVec3) -> PieceMesh {
    let mut m = turned(&[v2(0.0, -h), v2(r, -h), v2(r * 0.78, 0.0)], 8);
    m = shifted(m, at);
    m
}

/// Architrave, frieze and cornice along `run`, whose points lie at the height of the column tops.
/// Returns the stones of the architrave.
pub fn entablature(m: &mut BuildingModel, run: &Run, s: &EntablatureSpec) -> Vec<u32> {
    let c = s.order.canon();
    let (d, k) = (s.diameter, s.diameter * s.tall);
    let mut first = Vec::new();
    let lift = |f: Vec<Frame>, y: f64| -> Vec<Frame> {
        f.into_iter()
            .map(|f| Frame {
                at: f.at + DVec3::Y * y,
                ..f
            })
            .collect()
    };
    let cor = cornice(s.order, s.crown);
    let layers = [
        (
            stone_profile(&architrave(s.order), d, s.tall, s.face, s.back),
            0.0,
            s.stone,
            s.bearings.as_slice(),
        ),
        (
            stone_profile(
                &[v2(0.0, 0.0), v2(0.0, c.frieze)],
                d,
                s.tall,
                s.face,
                s.back,
            ),
            c.architrave * k,
            s.stone * 0.8,
            &[],
        ),
        (
            stone_profile(&cor.front, d, s.tall, s.face, s.back),
            (c.architrave + c.frieze) * k,
            s.stone * 0.6,
            &[],
        ),
    ];
    let bears = m.bears;
    for (i, (p, y, size, cuts)) in layers.into_iter().enumerate() {
        // the cornice stones reach back over the beam and carry the roof or the pediment
        for (a, b) in run.stones(size, cuts) {
            let f = lift(run.frames(a, b), y);
            let id = m.once(run_profile(&p, &f, false), s.stuff);
            if i == 0 {
                first.extend(id);
            }
        }
    }
    m.bears = false;
    let y2 = (c.architrave + c.frieze) * k;
    if let Some([x, y0, y1]) = cor.dentils {
        let h = (y1 - y0) * k;
        let pitch = 0.62 * h + 0.31 * h;
        let sh = m.shape(
            soft_box(v3(-0.333, 0.0, -0.02), v3(0.333, h, 0.10 * d), 0.004),
            s.stuff,
        );
        for (p, o, w) in run.spread(pitch, s.face + (x + 0.05) * d) {
            m.place(
                sh,
                p - o * 0.05 * d + DVec3::Y * (y2 + y0 * k),
                DMat3::from_rotation_y(yaw_of(o)),
                v3(w, 1.0, 1.0),
            );
        }
    }
    if let Some([x, y0, y1, reach]) = cor.modillions {
        let (h, deep) = ((y1 - y0) * k, (reach - x) * d);
        let sh = m.shape(modillion(0.24 * d, h, deep), s.stuff);
        for (p, o, _) in run.spread(0.62 * d, s.face + (x + reach) * 0.5 * d) {
            m.stand(sh, p - o * deep * 0.5 + DVec3::Y * (y2 + y1 * k), yaw_of(o));
        }
    }
    if !s.triglyphs.is_empty() {
        let w = s.triglyph_width();
        let t = 0.045 * d;
        let sh = m.shape(triglyph(w, c.frieze * k, t), s.stuff);
        // fillet with six drops below each triglyph
        let mut reg = soft_box(
            v3(-w * 0.5, -0.05 * d, -0.01),
            v3(w * 0.5, 0.0, 0.038 * d),
            0.003,
        );
        for i in 0..6 {
            let x = w * ((f64::from(i) + 0.5) / 6.0 - 0.5);
            join(
                &mut reg,
                &drop_cone(w * 0.062, 0.035 * d, v3(x, -0.05 * d, 0.020 * d)),
            );
        }
        let reg = m.shape(reg, s.stuff);
        // plate with three rows of drops under the cornice
        let greek = s.order == Order::GreekDoric;
        let (deep, drop) = (c.projection * d * if greek { 0.80 } else { 0.42 }, 0.03 * d);
        let mut mu = soft_box(v3(-w * 0.5, -drop, 0.0), v3(w * 0.5, 0.012, deep), 0.003);
        for i in 0..6 {
            for j in 0..3 {
                let p = v3(
                    w * ((f64::from(i) + 0.5) / 6.0 - 0.5),
                    -drop,
                    deep * (f64::from(j) + 0.6) / 3.2,
                );
                join(&mut mu, &drop_cone(w * 0.055, 0.016 * d, p));
            }
        }
        let mu = m.shape(mu, s.stuff);
        let stretches = run.stretches();
        let mut all: Vec<(f64, bool)> = s.triglyphs.iter().map(|t| (*t, true)).collect();
        for w in s.triglyphs.windows(2) {
            // plates over the metopes, not across corners
            if w[1] - w[0] < 3.5 * d && !stretches.iter().any(|s| s.from > w[0] && s.from < w[1]) {
                all.push(((w[0] + w[1]) * 0.5, false));
            }
        }
        for (t0, whole) in all {
            let Some(st) = stretches.iter().min_by(|a, b| {
                let far = |s: &Stretch| (s.from - t0).max(t0 - s.to);
                far(a).total_cmp(&far(b))
            }) else {
                continue;
            };
            let k0 = t0.clamp(st.from + 1e-6, st.to - 1e-6);
            let (p, o) = run.at(k0);
            let p = p + DVec3::Y.cross(o) * (t0 - k0) + o * s.face;
            if whole {
                m.stand(sh, p + DVec3::Y * c.architrave * k, yaw_of(o));
                m.stand(reg, p + DVec3::Y * (c.architrave - 0.068) * k, yaw_of(o));
            }
            if greek {
                let tilt = DMat3::from_rotation_y(yaw_of(o))
                    * DMat3::from_rotation_x((0.03 / c.projection).atan());
                m.place(
                    mu,
                    p + o * 0.03 * d + DVec3::Y * (y2 + 0.083 * k),
                    tilt,
                    DVec3::ONE,
                );
            }
        }
    }
    m.bears = bears;
    first
}

/// Middles of the triglyphs of one straight stretch whose columns stand at `axes` (corners
/// included): one over each column, `between` in each gap. The Greek way moves the end ones out
/// to the corner of the frieze, `face` in front of the axes; the Roman way leaves half a metope.
pub fn triglyph_places(axes: &[f64], face: f64, width: f64, between: u32, greek: bool) -> Vec<f64> {
    let mut a = axes.to_vec();
    let n = a.len();
    if n < 2 {
        return a;
    }
    if greek {
        a[0] -= face - width * 0.5;
        a[n - 1] += face - width * 0.5;
    }
    let mut out = vec![a[0]];
    for w in a.windows(2) {
        out.extend(
            (1..=between + 1).map(|i| w[0] + (w[1] - w[0]) * f64::from(i) / f64::from(between + 1)),
        );
    }
    out
}

/// Column axes from 0 to `length` for `n` columns whose end gaps are smaller by `contraction`.
pub fn column_axes(n: u32, length: f64, contraction: f64) -> Vec<f64> {
    let gaps = f64::from(n.max(2) - 1);
    let c = if n > 3 { contraction } else { 0.0 };
    let g = (length + 2.0 * c) / gaps;
    (0..n.max(2))
        .map(|i| {
            if i == 0 {
                0.0
            } else if i + 1 == n.max(2) {
                length
            } else {
                g * f64::from(i) - c
            }
        })
        .collect()
}

/// Columns along a run with their entablature.
#[derive(Clone, Debug, PartialEq)]
pub struct ColonnadeSpec {
    pub column: ColumnSpec,
    /// Stations of the columns along the run.
    pub axes: Vec<f64>,
    /// Triglyphs in each gap; Doric orders only.
    pub triglyphs_between: u32,
    pub tall: f64,
    pub back: f64,
    pub stone: f64,
    pub crown: bool,
}

/// Stands columns on `run`, whose points lie on the floor, and lays the entablature on them.
/// Works on rectangles and curves alike. Returns the height of the top of the cornice.
pub fn colonnade(m: &mut BuildingModel, run: &Run, s: &ColonnadeSpec) -> f64 {
    let shapes = column_shapes(m, &s.column);
    let h = shapes.height;
    let mut tops = Vec::new();
    for &a in &s.axes {
        let (mut p, o) = run.at(a);
        // on a corner the point itself is meant
        if let Some(i) = (0..run.pts.len()).find(|&i| (run.cum[i] - a).abs() < 1e-6) {
            p = run.pts[i];
        }
        let ids = stand_column(m, &shapes, p, yaw_of(o), DVec3::ONE);
        tops.push(ids[ids.len() - 1]);
        press_stack(m, &ids);
    }
    let up = Run::new(
        run.pts.iter().map(|p| *p + DVec3::Y * h).collect(),
        run.closed,
    );
    let mut e = EntablatureSpec {
        order: s.column.order,
        diameter: s.column.diameter,
        tall: s.tall,
        face: shapes.neck,
        back: s.back,
        stone: s.stone,
        bearings: Vec::new(),
        triglyphs: Vec::new(),
        crown: s.crown,
        stuff: s.column.stuff,
    };
    let st = up.stretches();
    e.bearings = s
        .axes
        .iter()
        .copied()
        .filter(|a| {
            !st.iter()
                .any(|s| (s.from - a).abs() < 0.01 || (s.to - a).abs() < 0.01)
        })
        .collect();
    if matches!(s.column.order, Order::Doric | Order::GreekDoric) {
        let l = up.length();
        for q in &st {
            let mut on: Vec<f64> = s
                .axes
                .iter()
                .copied()
                .filter(|a| *a > q.from - 0.01 && *a < q.to + 0.01)
                .collect();
            if up.closed && (q.to - l).abs() < 0.01 && s.axes.iter().any(|a| a.abs() < 0.01) {
                on.push(l);
            }
            e.triglyphs.extend(triglyph_places(
                &on,
                e.face,
                e.triglyph_width(),
                s.triglyphs_between,
                s.column.order == Order::GreekDoric,
            ));
        }
    }
    entablature(m, &up, &e);
    run.pts.first().map_or(0.0, |p| p.y) + h + e.height()
}

/// Notes that each piece stands on the one before it.
pub(crate) fn press_stack(m: &mut BuildingModel, ids: &[u32]) {
    let boxes: Vec<(DVec3, DVec3)> = ids
        .iter()
        .map(|&i| {
            let p = &m.pieces[i as usize];
            let s = &m.shapes[p.shape as usize];
            let at = |v: DVec3| {
                DVec3::from([0, 1, 2].map(|r| {
                    f64::from(p.m[r][0]) * v.x
                        + f64::from(p.m[r][1]) * v.y
                        + f64::from(p.m[r][2]) * v.z
                        + f64::from(p.m[r][3])
                }))
            };
            (at(v3(0.0, s.lo.y, 0.0)), (s.hi - s.lo) * 0.5)
        })
        .collect();
    for (w, b) in ids.windows(2).zip(boxes.windows(2)) {
        let area = (b[0].1.x.min(b[1].1.x) * b[0].1.z.min(b[1].1.z)).abs() * PI;
        m.contacts.push(crate::building_model::Contact {
            a: w[0],
            b: w[1],
            point: b[1].0,
            normal: DVec3::Y,
            area,
        });
    }
}

/// Gable over a portico front in the plane `z = front`, looking along +Z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PedimentSpec {
    pub order: Order,
    pub diameter: f64,
    /// Half width at the frieze face.
    pub half: f64,
    /// Rise over run.
    pub pitch: f64,
    pub front: f64,
    /// Top of the level cornice below.
    pub foot: f64,
    /// Thickness of the wall behind the raking cornice.
    pub back: f64,
    pub stone: f64,
    pub stuff: Stuff,
}

/// Raking cornice and recessed tympanum. Returns the height of the ridge over the raking cornice.
pub fn pediment(m: &mut BuildingModel, s: &PedimentSpec) -> f64 {
    let c = s.order.canon();
    let (d, p) = (s.diameter, c.projection);
    let greek = s.order == Order::GreekDoric;
    let mut f = vec![v2(0.0, 0.0)];
    if greek {
        f.extend([
            v2(0.02, 0.0),
            v2(0.03, 0.035),
            v2(p - 0.02, 0.035),
            v2(p - 0.02, 0.025),
            v2(p, 0.025),
            v2(p, 0.17),
        ]);
        f.extend(quarter(v2(p + 0.01, 0.175), v2(p + 0.09, 0.28), true));
        f.push(v2(p + 0.09, 0.30));
    } else {
        f.extend(s_curve(v2(0.01, 0.005), v2(0.075, 0.09), true));
        f.extend([v2(0.085, 0.095), v2(0.085, 0.20), v2(0.17, 0.205)]);
        f.extend(quarter(v2(0.17, 0.205), v2(0.22, 0.255), true));
        let x = p * 0.76;
        f.extend([
            v2(0.23, 0.26),
            v2(x - 0.03, 0.26),
            v2(x - 0.03, 0.25),
            v2(x, 0.25),
            v2(x, 0.41),
        ]);
        f.extend(s_curve(v2(x, 0.41), v2(x + 0.035, 0.45), true));
        f.extend(s_curve(v2(x + 0.04, 0.46), v2(p, 0.60), false));
        f.push(v2(p, 0.635));
    }
    let high = f[f.len() - 1].y * d;
    let prof = stone_profile(&f, d, 1.0, 0.0, s.back);
    let k = (1.0 + s.pitch * s.pitch).sqrt();
    // the raking soffit comes down onto the edge of the level cornice
    let (edge, soffit) = if greek {
        (p, 0.025)
    } else {
        (p * 0.76 + 0.04, 0.25)
    };
    let y0 = s.foot + (s.pitch * edge - soffit) * d;
    let up = DVec3::Y * k;
    let at = |x: f64| v3(x, y0 + (s.half - x.abs()) * s.pitch, s.front);
    let n = ((s.half * k / s.stone).round()).max(2.0) as usize;
    let bears = m.bears;
    m.bears = false;
    for side in [1.0, -1.0] {
        for i in 0..n {
            // from the eaves to the ridge; the last stone is the shared top one
            let x = |i: usize| s.half * (1.0 - i as f64 / (n as f64 + 0.35));
            let mut fr = vec![
                Frame {
                    at: at(x(i) * side),
                    out: DVec3::Z,
                    up,
                },
                Frame {
                    at: at((x(i + 1) + 0.002) * side),
                    out: DVec3::Z,
                    up,
                },
            ];
            if i == 0 {
                fr[0].out = v3(side, -s.pitch, 1.0);
            }
            if side > 0.0 {
                fr.reverse();
            }
            m.once(run_profile(&prof, &fr, false), s.stuff);
        }
    }
    let xl = s.half * (1.0 - n as f64 / (n as f64 + 0.35));
    m.once(
        run_profile(
            &prof,
            &[-xl, 0.0, xl].map(|x| Frame {
                at: at(x),
                out: DVec3::Z,
                up,
            }),
            false,
        ),
        s.stuff,
    );
    // tympanum: courses of slabs under the slope
    let rise = y0 + s.half * s.pitch - s.foot + 0.05;
    let courses = (rise / (0.62 * d)).round().max(2.0);
    m.bears = bears;
    for i in 0..courses as usize {
        let (a, b) = (rise * i as f64 / courses, rise * (i + 1) as f64 / courses);
        let wide = |y: f64| (s.half + (y0 - s.foot + 0.05 - y) / s.pitch).clamp(0.0, s.half);
        let (wa, wb) = (wide(a), wide(b));
        let cuts = ((2.0 * wa / s.stone).round().max(1.0)) as usize;
        for j in 0..cuts {
            let x0 = -wa + 2.0 * wa * j as f64 / cuts as f64;
            let x1 = -wa + 2.0 * wa * (j + 1) as f64 / cuts as f64;
            let mut poly = vec![v2(x0, a), v2(x1, a)];
            let top = |x: f64| {
                if x.abs() <= wb {
                    b
                } else {
                    a + (b - a) * (wa - x.abs()) / (wa - wb).max(1e-9)
                }
            };
            poly.push(v2(x1, top(x1)));
            for x in [wb, 0.0, -wb] {
                if x < x1 - 1e-6 && x > x0 + 1e-6 && x != 0.0 {
                    poly.push(v2(x, b));
                }
            }
            poly.push(v2(x0, top(x0)));
            poly.dedup_by(|p, q| p.distance(*q) < 1e-3);
            // a corner stone ends in a point: its last corner is its first
            if poly.len() > 1 && poly[0].distance(poly[poly.len() - 1]) < 1e-3 {
                poly.pop();
            }
            if poly.len() > 2 {
                m.once(
                    shifted(
                        plate(&poly, -s.back.min(0.6), 0.0, 0.004),
                        v3(0.0, s.foot, s.front),
                    ),
                    s.stuff,
                );
            }
        }
    }
    y0 + s.half * s.pitch + high * k
}

/// How a low gabled roof is covered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GableSpec {
    /// Half width at the eaves.
    pub half: f64,
    pub eaves: f64,
    pub pitch: f64,
    pub from: f64,
    pub to: f64,
    /// Width across and length down the slope of one tile or sheet.
    pub tile: DVec2,
    pub thick: f64,
    /// Upright ornaments at the lower ends of the cover tiles.
    pub antefixes: bool,
    pub stuff: Stuff,
}

/// Pan and cover tiles on both slopes, ridge tiles, and solid wedges under them in place of a roof
/// frame. The ridge runs along Z.
pub fn gable_roof(m: &mut BuildingModel, s: &GableSpec) {
    let core = [
        v2(-s.half + 0.05, 0.0),
        v2(s.half - 0.05, 0.0),
        v2(0.0, (s.half - 0.05) * s.pitch),
    ];
    let bays = ((s.to - s.from) / 4.0).round().max(1.0);
    for i in 0..bays as usize {
        let z = |i: usize| s.from + (s.to - s.from) * i as f64 / bays;
        m.once(
            shifted(plate(&core, z(i), z(i + 1), 0.001), DVec3::Y * s.eaves),
            Stuff::Timber,
        );
    }
    gable_tiles(m, s);
}

/// The tiles of [`gable_roof`] alone, for a roof whose rafters are built. Their undersides lie in
/// the plane from the eaves up, with a joint every `(to - from) / tile.x`, rounded.
pub fn gable_tiles(m: &mut BuildingModel, s: &GableSpec) {
    let k = (1.0 + s.pitch * s.pitch).sqrt();
    let len = s.half * k;
    let nu = ((s.to - s.from) / s.tile.x).round().max(1.0);
    let nv = (len / s.tile.y).round().max(1.0);
    let (w, l) = ((s.to - s.from) / nu, len / nv);
    let bears = m.bears;
    m.bears = false;
    let pan = m.shape(
        soft_box(
            v3(-0.5, 0.0, -w * 0.5 + 0.001),
            v3(0.5, s.thick, w * 0.5 - 0.001),
            0.004,
        ),
        s.stuff,
    );
    let r = (w * 0.16).min(0.12);
    // cover tile as a little roof of its own, thicker at the lower end
    let ring = |x: f64, g: f64| {
        [
            (-r, 0.0),
            (r, 0.0),
            (r, r * 0.35),
            (0.0, r * 0.95),
            (-r, r * 0.35),
        ]
        .map(|(z, y)| v3(x, y * g, z * g))
        .to_vec()
    };
    let rows = [ring(0.5, 1.06), ring(-0.5, 0.96)];
    let mut cover = skin(&rows, true);
    join(&mut cover, &lid(&rows[0], DVec3::X));
    join(&mut cover, &lid(&rows[1], -DVec3::X));
    let cover = m.shape(cover, s.stuff);
    let ante = s.antefixes.then(|| {
        let mut o: Vec<DVec2> = (0..=16)
            .map(|i| {
                let a = PI * f64::from(i) / 16.0;
                let r2 = 1.0 - 0.12 * (a * 8.0).cos().abs();
                v2(a.cos() * r * 1.5 * r2, r * 1.2 + a.sin() * r * 2.4 * r2)
            })
            .collect();
        o.extend([v2(-r * 1.2, 0.0), v2(r * 1.2, 0.0)]);
        m.shape(plate(&o, -0.05, 0.03, 0.012), s.stuff)
    });
    for side in [1.0, -1.0] {
        let tilt = DMat3::from_rotation_z(-side * s.pitch.atan());
        let turn = if side > 0.0 {
            DMat3::IDENTITY
        } else {
            DMat3::from_rotation_y(PI)
        };
        for i in 0..nu as usize {
            let z = s.from + w * (i as f64 + 0.5);
            for j in 0..nv as usize {
                let v = l * (j as f64 + 0.5);
                let x = s.half - v / k;
                let y = s.eaves + v * s.pitch / k + 0.004 + if j % 2 == 1 { 0.003 } else { 0.0 };
                m.place(pan, v3(side * x, y, z), tilt, v3(l + 0.03, 1.0, 1.0));
                let up = DVec3::Y * s.thick;
                m.place(
                    cover,
                    v3(side * x, y, z - w * 0.5) + up,
                    tilt * turn,
                    v3(l, 1.0, 1.0),
                );
            }
            if let Some(a) = ante {
                m.stand(
                    a,
                    v3(side * (s.half + 0.02), s.eaves + s.thick, z - w * 0.5),
                    side * PI * 0.5,
                );
            }
        }
    }
    let top = s.eaves + len * s.pitch / k + s.thick;
    let f = |z: f64| Frame {
        at: v3(0.0, top, z),
        out: DVec3::X,
        up: DVec3::Y,
    };
    let rr = r * 1.7;
    let prof = [
        v2(-rr, -rr * s.pitch - 0.02),
        v2(rr, -rr * s.pitch - 0.02),
        v2(rr, rr * 0.25),
        v2(0.0, rr * 0.8),
        v2(-rr, rr * 0.25),
    ];
    let nr = ((s.to - s.from) / 1.0).round().max(1.0);
    let ridge = m.shape(
        run_profile(
            &prof,
            &[
                f(nr.recip() * (s.to - s.from) * 0.5 - 0.001),
                f(-nr.recip() * (s.to - s.from) * 0.5 + 0.001),
            ],
            false,
        ),
        s.stuff,
    );
    for i in 0..nr as usize {
        m.stand(
            ridge,
            v3(0.0, 0.0, s.from + (s.to - s.from) * (i as f64 + 0.5) / nr),
            0.0,
        );
    }
    m.bears = bears;
}

/// Parapet of turned balusters between pedestals.
#[derive(Clone, Copy, Debug)]
pub struct BalustradeSpec {
    pub height: f64,
    /// Width of the pedestals along the run.
    pub post: f64,
    pub thick: f64,
    /// Distance of the balusters.
    pub pitch: f64,
    pub stuff: Stuff,
}

impl BalustradeSpec {
    pub fn new(height: f64, stuff: Stuff) -> Self {
        Self {
            height,
            post: height * 0.62,
            thick: height * 0.34,
            pitch: height * 0.25,
            stuff,
        }
    }
}

/// Lays a balustrade on `run`, whose points lie on its foot, with pedestals at the stations
/// `posts` (sorted; the last connects back to the first on a closed run).
pub fn balustrade(m: &mut BuildingModel, run: &Run, posts: &[f64], s: &BalustradeSpec) {
    let (h, t) = (s.height, s.thick * 0.5);
    let bears = m.bears;
    m.bears = false;
    let (y0, y1) = (0.17 * h, 0.84 * h);
    let bh = y1 - y0;
    let r = bh * 0.155;
    let mut p = vec![
        v2(0.0, 0.0),
        v2(r, 0.0),
        v2(r, 0.07 * bh),
        v2(r * 0.72, 0.09 * bh),
        v2(r * 0.60, 0.13 * bh),
    ];
    // belly, neck, cap
    p.extend((0..=12).map(|i| {
        let t = f64::from(i) / 12.0;
        let q = (PI * t.powf(0.62)).sin().powf(1.15) * 0.56 + 0.44 - 0.02 * t;
        v2(r * q, bh * (0.15 + 0.66 * t))
    }));
    p.extend([
        v2(r * 0.68, 0.83 * bh),
        v2(r * 0.68, 0.86 * bh),
        v2(r * 0.52, 0.87 * bh),
        v2(r * 0.55, 0.90 * bh),
        v2(r * 0.92, 0.93 * bh),
        v2(r, 0.935 * bh),
        v2(r, bh),
        v2(0.0, bh),
    ]);
    let far: Vec<DVec2> = p.iter().step_by(3).copied().chain([v2(0.0, bh)]).collect();
    let b = m.shape_lods(
        lods(
            turned(&p, 24),
            turned(&p, 12),
            turned(&far, 6),
            [60.0, 14.0],
        ),
        s.stuff,
    );
    let foot = vec![
        v2(-t, 0.0),
        v2(t, 0.0),
        v2(t, 0.09 * h),
        v2(t * 0.90, 0.115 * h),
        v2(t * 0.82, y0 - 0.006),
        v2(t * 0.80, y0),
        v2(-t * 0.80, y0),
        v2(-t * 0.82, y0 - 0.006),
        v2(-t * 0.90, 0.115 * h),
        v2(-t, 0.09 * h),
    ];
    let rail = vec![
        v2(-t * 0.78, y1),
        v2(t * 0.78, y1),
        v2(t * 0.80, y1 + 0.02 * h),
        v2(t * 0.98, y1 + 0.05 * h),
        v2(t * 1.08, y1 + 0.055 * h),
        v2(t * 1.08, y1 + 0.115 * h),
        v2(t * 0.98, y1 + 0.135 * h),
        v2(0.0, h),
        v2(-t * 0.98, y1 + 0.135 * h),
        v2(-t * 1.08, y1 + 0.115 * h),
        v2(-t * 1.08, y1 + 0.055 * h),
        v2(-t * 0.98, y1 + 0.05 * h),
        v2(-t * 0.80, y1 + 0.02 * h),
    ];
    let mut pp = vec![
        v2(0.03 * h, 0.0),
        v2(0.03 * h, 0.10 * h),
        v2(0.0, 0.14 * h),
        v2(0.0, y1 - 0.01 * h),
        v2(0.02 * h, y1 + 0.01 * h),
        v2(0.05 * h, y1 + 0.05 * h),
        v2(0.07 * h, y1 + 0.055 * h),
        v2(0.07 * h, y1 + 0.12 * h),
        v2(0.05 * h, h * 1.012),
    ];
    pp = soften(&pp, 0.005);
    let post = m.shape(plan_solid(&rect(s.post * 0.5, t * 0.95), &pp), s.stuff);
    let l = run.length();
    for (i, &a) in posts.iter().enumerate() {
        let (q, o) = run.at(a);
        m.stand(post, q, yaw_of(o));
        let b1 = match posts.get(i + 1) {
            Some(&b) => b,
            None if run.closed => posts[0] + l,
            None => continue,
        };
        let (from, to) = (a + s.post * 0.5, b1 - s.post * 0.5);
        if to - from < 0.12 {
            continue;
        }
        for prof in [&foot, &rail] {
            m.once(run_profile(prof, &run.frames(from, to), false), s.stuff);
        }
        let n = ((to - from) / s.pitch).round().max(1.0);
        for j in 0..n as usize {
            let (q, o) = run.at(from + (to - from) * (j as f64 + 0.5) / n);
            m.stand(b, q + DVec3::Y * y0, yaw_of(o));
        }
    }
    m.bears = bears;
}
