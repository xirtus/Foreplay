// SPDX-License-Identifier: MPL-2.0
//! Cast staff work for the Court of Honor (`foreplay-polyamour::fair_court_kit`).
//!
//! Licensed under `MPL-2.0`.
//!
//! "Staff" was plaster of Paris and jute fibre, cast in moulds in sheets and sections, nailed to
//! a frame of timber and iron and painted off-white. A cornice came in lengths of a few feet, a
//! column shaft in half-round sections, a frieze ornament as one casting: that is how the pieces
//! are cut here. Lengths are metres; measures that were published in feet go through [`FT`].

use crate::building_model::{BuildingModel, ModelPiece, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, plate, shifted, soft_box, tube};
use crate::classical::*;
use crate::classical_column::*;
use crate::classical_run::{Run, modillion, press_stack, yaw_of};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// One foot in metres.
pub const FT: f64 = 0.3048;
/// Painted plaster.
pub const STAFF: Stuff = Stuff::Stucco;
/// Joint between two castings.
pub const JOINT: f64 = 0.0025;

/// Colours of the pieces, read by the example's material.
pub mod tone {
    /// Plain castings.
    pub const WALL: f32 = 0.0;
    /// Ornament with deep hollows, where soot stays.
    pub const CARVED: f32 = 1.0;
    /// Under water level or close to it.
    pub const QUAY: f32 = 2.0;
    /// Ceilings, dark inside.
    pub const INNER: f32 = 3.0;
    /// Back walls of passages and porches, where little light comes.
    pub const DEEP: f32 = 4.0;
    /// Slabs of a floor indoors, pale and dark.
    pub const PALE: f32 = 6.0;
    pub const DARK: f32 = 7.0;
}

/// A block cut into a grid of blocks no larger than `most` along each axis.
pub(crate) fn tiles(m: &mut BuildingModel, lo: DVec3, hi: DVec3, most: DVec3, stuff: Stuff) {
    let n = ((hi - lo) / most).ceil().max(DVec3::ONE);
    let d = (hi - lo) / n;
    let shape = m.shape(soft_box(-d * 0.5 + 0.001, d * 0.5 - 0.001, 0.004), stuff);
    for i in 0..n.x as i32 {
        for j in 0..n.y as i32 {
            for k in 0..n.z as i32 {
                m.stand(
                    shape,
                    lo + d * (v3(f64::from(i), f64::from(j), f64::from(k)) + 0.5),
                    0.0,
                );
            }
        }
    }
}

/// A hollow block of plates `t` thick: top and four sides, open below.
pub(crate) fn shell_box(m: &mut BuildingModel, lo: DVec3, hi: DVec3, t: f64, stuff: Stuff) {
    let most = v3(2.6, 1.6, 2.6);
    tiles(
        m,
        v3(lo.x, hi.y - t.min((hi.y - lo.y) * 0.4), lo.z),
        hi,
        most,
        stuff,
    );
    let y = hi.y - t.min((hi.y - lo.y) * 0.4);
    for (a, b) in [
        (v3(lo.x, lo.y, hi.z - t), v3(hi.x, y, hi.z)),
        (v3(lo.x, lo.y, lo.z), v3(hi.x, y, lo.z + t)),
        (v3(lo.x, lo.y, lo.z + t), v3(lo.x + t, y, hi.z - t)),
        (v3(hi.x - t, lo.y, lo.z + t), v3(hi.x, y, hi.z - t)),
    ] {
        tiles(m, a, b, most, stuff);
    }
}

/// Bends or moves every point of a mesh; normals follow the turn `t`.
pub(crate) fn moved(mut m: PieceMesh, t: DMat3, at: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = (t * DVec3::from(v.pos.map(f64::from)) + at)
            .as_vec3()
            .to_array();
        v.normal = (t * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    m
}

/// Closes a front profile `(out, up)` into a solid that reaches back to `-back`.
pub(crate) fn solid(front: &[DVec2], back: f64) -> Vec<DVec2> {
    let mut p = soften(front, 0.006);
    let (a, b) = (p[0].y, p[p.len() - 1].y);
    p.insert(0, v2(-back, a));
    p.push(v2(-back, b));
    p
}

/// Runs a closed profile along points in castings about `size` long, whole round the corners.
pub(crate) fn rail(
    m: &mut BuildingModel,
    pts: &[DVec3],
    closed: bool,
    profile: &[DVec2],
    size: f64,
) {
    let run = Run::new(pts.to_vec(), closed);
    if run.length() < 1e-6 {
        return;
    }
    if closed && run.stretches().iter().all(|s| s.turns == [0.0; 2]) {
        // a smooth ring has no corners to be whole round
        let n = (run.length() / size).round().max(3.0);
        for i in 0..n as usize {
            let at = |i: usize| run.length() * i as f64 / n;
            m.once(
                run_profile(
                    profile,
                    &run.frames(at(i) + JOINT * 0.5, at(i + 1) - JOINT * 0.5),
                    false,
                ),
                STAFF,
            );
        }
        return;
    }
    for (a, b) in run.stones(size, &[]) {
        let (first, last) = (!closed && a < 1e-6, !closed && b > run.length() - 1e-6);
        let a = a + if first { 0.0 } else { JOINT * 0.5 };
        let b = b - if last { 0.0 } else { JOINT * 0.5 };
        m.once(run_profile(profile, &run.frames(a, b), false), STAFF);
    }
}

/// Even places about `pitch` apart, `out` in front of the run. Returns too short to carry one are
/// skipped.
pub(crate) fn teeth(run: &Run, pitch: f64, out: f64) -> Vec<(DVec3, DVec3, f64)> {
    let mut v = Vec::new();
    for s in run.stretches() {
        let (e0, e1) = (s.turns[0] * out, s.turns[1] * out);
        let l = s.to - s.from + e0 + e1;
        if l < pitch * 0.55 {
            continue;
        }
        let n = (l / pitch).round().max(1.0);
        for i in 0..n as usize {
            let t = s.from - e0 + (i as f64 + 0.5) * l / n;
            let k = t.clamp(s.from + 1e-6, s.to - 1e-6);
            let (p, o) = run.at(k);
            v.push((p + o * out + DVec3::Y.cross(o) * (t - k), o, l / n));
        }
    }
    v
}

/// Ornament on the crown moulding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crown {
    Plain,
    /// Shells and masks standing on the gutter edge.
    Shells,
}

/// A Corinthian or Ionic entablature in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entab {
    pub architrave: f64,
    pub frieze: f64,
    pub cornice: f64,
    pub projection: f64,
    /// Lower column diameter: scales the breaks of the architrave.
    pub d: f64,
    /// How far the stones reach back behind the run.
    pub back: f64,
    pub dentils: bool,
    /// Distance of the brackets; 0 leaves them out.
    pub brackets: f64,
    pub crown: Crown,
    /// Length of one casting.
    pub cast: f64,
}

impl Entab {
    /// Vignola's shares for a total height `h` over columns of diameter `d`.
    pub fn corinthian(h: f64, d: f64) -> Self {
        Self {
            architrave: h * 0.30,
            frieze: h * 0.29,
            cornice: h * 0.41,
            projection: h * 0.40,
            d,
            back: d * 0.9,
            dentils: true,
            brackets: h * 0.235,
            crown: Crown::Plain,
            cast: 2.4,
        }
    }
    pub fn height(&self) -> f64 {
        self.architrave + self.frieze + self.cornice
    }
}

/// Lays the entablature on `pts`, which lie at its foot in the plane of the frieze.
pub(crate) fn entab(m: &mut BuildingModel, pts: &[DVec3], closed: bool, e: &Entab) {
    let bears = m.bears;
    let tint = m.tint;
    let (a, d) = (e.architrave, e.d);
    let mut f = vec![
        v2(0.0, 0.0),
        v2(0.0, a * 0.20),
        v2(0.016 * d, a * 0.21),
        v2(0.016 * d, a * 0.46),
        v2(0.036 * d, a * 0.47),
        v2(0.036 * d, a * 0.76),
    ];
    f.extend(s_curve(
        v2(0.042 * d, a * 0.77),
        v2(0.095 * d, a * 0.91),
        true,
    ));
    f.extend([v2(0.105 * d, a * 0.92), v2(0.105 * d, a)]);
    let up = |y: f64| -> Vec<DVec3> { pts.iter().map(|p| *p + DVec3::Y * y).collect() };
    rail(m, pts, closed, &solid(&f, e.back), e.cast);
    rail(
        m,
        &up(a),
        closed,
        &solid(&[v2(0.0, 0.0), v2(0.0, e.frieze)], e.back),
        e.cast,
    );
    m.bears = false;
    let (h, p) = (e.cornice, e.projection);
    let mut c = vec![v2(0.0, 0.0)];
    c.extend(s_curve(
        v2(0.02 * p, 0.01 * h),
        v2(0.09 * p, 0.10 * h),
        true,
    ));
    let (dy, db) = if e.dentils {
        ([0.115 * h, 0.245 * h], 0.105 * p)
    } else {
        ([0.115 * h, 0.12 * h], 0.10 * p)
    };
    c.extend([v2(db, dy[0] - 0.005 * h), v2(db, dy[1] + 0.015 * h)]);
    c.push(v2(0.20 * p, dy[1] + 0.017 * h));
    c.extend(quarter(
        v2(0.205 * p, dy[1] + 0.025 * h),
        v2(0.27 * p, dy[1] + 0.095 * h),
        true,
    ));
    let b0 = dy[1] + 0.10 * h;
    c.extend([v2(0.285 * p, b0), v2(0.285 * p, 0.555 * h)]);
    c.extend([
        v2(0.74 * p, 0.555 * h),
        v2(0.74 * p, 0.540 * h),
        v2(0.785 * p, 0.540 * h),
        v2(0.785 * p, 0.715 * h),
    ]);
    c.extend(s_curve(
        v2(0.785 * p, 0.715 * h),
        v2(0.83 * p, 0.765 * h),
        true,
    ));
    c.extend([v2(0.835 * p, 0.775 * h), v2(0.835 * p, 0.79 * h)]);
    c.extend(s_curve(v2(0.835 * p, 0.79 * h), v2(p, 0.95 * h), false));
    c.extend([v2(p, 0.955 * h), v2(p, h)]);
    let y0 = a + e.frieze;
    rail(m, &up(y0), closed, &solid(&c, e.back), e.cast);
    let run = Run::new(up(y0), closed);
    m.tint = tone::CARVED;
    if e.dentils {
        let w = (dy[1] - dy[0]) * 0.95;
        let s = m.shape(
            soft_box(
                v3(-0.33, 0.0, -0.02),
                v3(0.33, dy[1] - dy[0], 0.09 * p),
                0.005,
            ),
            STAFF,
        );
        for (q, o, w) in teeth(&run, w, db) {
            m.place(
                s,
                q + DVec3::Y * dy[0],
                DMat3::from_rotation_y(yaw_of(o)),
                v3(w, 1.0, 1.0),
            );
        }
    }
    if e.brackets > 0.0 {
        let (bh, deep) = (0.552 * h - b0, 0.44 * p);
        let mut b = modillion(e.brackets * 0.42, bh * 0.92, deep);
        // small cap moulding round the bracket head
        join(
            &mut b,
            &soft_box(
                v3(-e.brackets * 0.25, -bh * 0.10, 0.0),
                v3(e.brackets * 0.25, 0.002, deep * 1.04),
                0.004,
            ),
        );
        let s = m.shape(b, STAFF);
        for (q, o, _) in teeth(&run, e.brackets, 0.285 * p) {
            m.stand(s, q + DVec3::Y * (0.5555 * h), yaw_of(o));
        }
    }
    if e.crown == Crown::Shells {
        let s = shell(m, h * 0.62);
        for (q, o, _) in teeth(&run, h * 0.95, 0.90 * p) {
            m.stand(s, q + DVec3::Y * (h - 0.003), yaw_of(o));
        }
    }
    m.tint = tint;
    m.bears = bears;
}

/// Scallop shell of height `h`, standing on Y = 0 and facing +Z.
pub(crate) fn shell(m: &mut BuildingModel, h: f64) -> u32 {
    let mk = |nr: usize, na: usize| {
        let rows: Vec<Vec<DVec3>> = (0..=nr)
            .map(|i| {
                let t = i as f64 / nr as f64;
                (0..=na)
                    .map(|j| {
                        let a = PI * (j as f64 / na as f64) * 1.12 - 0.06 * PI;
                        let rib = (a * 9.0).cos().abs();
                        let r = h * 0.56 * t * (0.94 + 0.06 * rib);
                        let z = h * (0.10 + 0.24 * t * t - 0.05 * t * (1.0 - rib));
                        v3(-a.cos() * r, h * 0.36 + a.sin() * r, z)
                    })
                    .collect()
            })
            .collect();
        let mut s = skin(&rows, false);
        let back: Vec<Vec<DVec3>> = rows
            .iter()
            .rev()
            .map(|r| r.iter().map(|p| *p - DVec3::Z * h * 0.05).collect())
            .collect();
        join(&mut s, &skin(&back, false));
        join(
            &mut s,
            &soft_box(
                v3(-h * 0.42, 0.0, -h * 0.05),
                v3(h * 0.42, h * 0.30, h * 0.16),
                h * 0.04,
            ),
        );
        s
    };
    m.shape_lods(lods(mk(8, 72), mk(3, 24), mk(1, 8), [60.0, 14.0]), STAFF)
}

/// How a cast column is made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaft {
    pub order: Order,
    /// Lower diameter.
    pub d: f64,
    /// Base, shaft and capital together, without the plinth.
    pub height: f64,
    /// Share of the shaft from the foot whose flutes are filled in.
    pub filled: f64,
    pub flutes: u32,
}

fn flute_ring(r: f64, y: f64, flutes: u32, open: f64, steps: usize) -> Vec<DVec3> {
    let pitch = TAU / f64::from(flutes);
    let half = 0.40 * pitch;
    let mut ring = Vec::with_capacity(flutes as usize * (steps + 1));
    for k in 0..flutes {
        let mid = (f64::from(k) + 0.5) * pitch;
        for j in 0..=steps {
            let q = -(PI * j as f64 / steps as f64).cos();
            let a = mid + q * half;
            let r = r - r * half * 0.85 * (1.0 - q * q).max(0.0).sqrt() * open;
            ring.push(v3(a.cos() * r, y, -a.sin() * r));
        }
    }
    ring
}

/// Shapes of a cast column: base, shaft sections with entasis, capital.
pub(crate) fn staff_column(m: &mut BuildingModel, s: &Shaft) -> ColumnShapes {
    let (c, d) = (s.order.canon(), s.d);
    let scale = |mut q: PieceMesh| {
        for v in &mut q.vertices {
            v.pos = v.pos.map(|p| p * d as f32);
        }
        q
    };
    let foot = c.base * d;
    let mut parts = vec![(
        m.shape_lods(
            lods(
                scale(base(s.order, 72)),
                scale(base(s.order, 32)),
                scale(base(s.order, 14)),
                [140.0, 40.0],
            ),
            STAFF,
        ),
        0.0,
    )];
    let shaft = s.height - foot - c.capital * d;
    let n = (shaft / 2.6).round().clamp(2.0, 6.0);
    let fill = shaft * s.filled;
    let w = 0.4 * TAU / f64::from(s.flutes.max(1)) * d * 0.5;
    let stop = 0.09 * d;
    let open = |y: f64| {
        if s.flutes == 0 {
            return 0.0;
        }
        let low = if fill > 0.0 { fill } else { stop };
        let e = (y - low).min(shaft - stop - y);
        if e <= 0.0 {
            0.0
        } else if e >= w {
            1.0
        } else {
            (1.0 - (1.0 - e / w).powi(2)).max(0.0).sqrt()
        }
    };
    // from the bottom up: where rings are needed so that flute ends come out round
    let ends = |y0: f64, y1: f64| -> Vec<f64> {
        let mut ys = vec![y0, y0 + 0.0015, y1 - 0.0015, y1];
        ys.extend((1..4).map(|k| y0 + (y1 - y0) * f64::from(k) / 4.0));
        if s.flutes > 0 {
            for k in 0..=6 {
                let e = w * (1.0 - (f64::from(k) / 6.0 * FRAC_PI_2).cos());
                let low = if fill > 0.0 { fill } else { stop };
                ys.extend(
                    [low + e, shaft - stop - e]
                        .into_iter()
                        .filter(|e| *e > y0 + 0.002 && *e < y1 - 0.002),
                );
            }
        }
        ys.sort_by(f64::total_cmp);
        ys.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        ys
    };
    for i in 0..n as usize {
        let (y0, y1) = (shaft * i as f64 / n, shaft * (i + 1) as f64 / n);
        let ring = |y: f64, steps: usize| {
            let r = entasis(s.order, (y / shaft).clamp(0.0, 1.0)) * d * 0.5
                - if y == y0 || y == y1 { 0.0015 } else { 0.0 };
            if steps == 0 || s.flutes == 0 {
                let k = if steps == 0 { 18 } else { steps * 9 };
                let r = r * if y > fill && s.flutes > 0 { 0.985 } else { 1.0 };
                (0..k)
                    .map(|j| {
                        let a = TAU * j as f64 / k as f64;
                        v3(a.cos() * r, y - y0, -a.sin() * r)
                    })
                    .collect()
            } else {
                flute_ring(r, y - y0, s.flutes, open(y), steps)
            }
        };
        let make = |ys: &[f64], steps: usize| {
            let rows: Vec<Vec<DVec3>> = ys.iter().map(|&y| ring(y, steps)).collect();
            let mut q = skin(&rows, true);
            join(&mut q, &fan_lid(&rows[0], -DVec3::Y));
            join(&mut q, &fan_lid(&rows[rows.len() - 1], DVec3::Y));
            q
        };
        let ys = ends(y0, y1);
        parts.push((
            m.shape_lods(
                lods(make(&ys, 8), make(&ys, 3), make(&[y0, y1], 0), [70.0, 12.0]),
                STAFF,
            ),
            foot + y0,
        ));
    }
    let cap = |q| scale(capital(s.order, false, q));
    parts.push((
        m.shape_lods(lods(cap(2), cap(1), cap(0), [70.0, 18.0]), STAFF),
        s.height - c.capital * d,
    ));
    ColumnShapes {
        parts,
        height: s.height,
        neck: d * 0.5 * c.top,
    }
}

/// Stands a column with its contacts; the capital counts as carved.
pub(crate) fn set_column(m: &mut BuildingModel, c: &ColumnShapes, at: DVec3, yaw: f64) {
    let bears = m.bears;
    m.bears = true;
    let ids = stand_column(m, c, at, yaw, DVec3::ONE);
    if let Some(&i) = ids.last() {
        m.pieces[i as usize].tint = tone::CARVED;
    }
    press_stack(m, &ids);
    m.bears = bears;
}

/// Flat fluted column `w` wide standing `out` in front of Z = 0.
pub(crate) fn staff_pilaster(
    m: &mut BuildingModel,
    order: Order,
    w: f64,
    out: f64,
    height: f64,
    flutes: u32,
    filled: f64,
) -> ColumnShapes {
    let mut c = pilaster_shapes(
        m,
        &ColumnSpec {
            height: Some(height),
            ..ColumnSpec::new(order, w, STAFF)
        },
        w,
        out,
    );
    if flutes == 0 {
        return c;
    }
    let (Some(&foot), Some(&head)) = (c.parts.first(), c.parts.last()) else {
        return c;
    };
    let y0 = c.parts[1].1;
    let shaft = head.1 - y0;
    let n = (shaft / 2.6).round().max(1.0);
    let pitch = w / (f64::from(flutes) + 0.35);
    let half = pitch * 0.36;
    let stop = w * 0.10;
    let low = (shaft * filled).max(stop);
    let open = |y: f64| {
        let e = (y - low).min(shaft - stop - y);
        if e <= 0.0 {
            0.0
        } else if e >= half {
            1.0
        } else {
            (1.0 - (1.0 - e / half).powi(2)).max(0.0).sqrt()
        }
    };
    let ring = |y: f64, lift: f64, steps: usize| {
        let mut r = vec![v3(-w * 0.5, y - lift, -0.02), v3(-w * 0.5, y - lift, out)];
        for k in 0..flutes {
            let mid = (f64::from(k) - (f64::from(flutes) - 1.0) * 0.5) * pitch;
            for j in 0..=steps {
                let q = -(PI * j as f64 / steps as f64).cos();
                r.push(v3(
                    mid + q * half,
                    y - lift,
                    out - half * 0.8 * (1.0 - q * q).max(0.0).sqrt() * open(y),
                ));
            }
        }
        r.extend([v3(w * 0.5, y - lift, out), v3(w * 0.5, y - lift, -0.02)]);
        r
    };
    c.parts = vec![foot];
    for i in 0..n as usize {
        let (a, b) = (shaft * i as f64 / n, shaft * (i + 1) as f64 / n);
        let mut ys = vec![a + JOINT * 0.5, b - JOINT * 0.5];
        for k in 0..=5 {
            let e = half * (1.0 - (f64::from(k) / 5.0 * FRAC_PI_2).cos());
            ys.extend(
                [low + e, shaft - stop - e]
                    .into_iter()
                    .filter(|e| *e > a + 0.01 && *e < b - 0.01),
            );
        }
        ys.sort_by(f64::total_cmp);
        let make = |steps: usize| {
            let rows: Vec<Vec<DVec3>> = ys.iter().map(|&y| ring(y, a, steps)).collect();
            let mut q = skin(&rows, true);
            join(&mut q, &lid(&rows[0], -DVec3::Y));
            join(&mut q, &lid(&rows[rows.len() - 1], DVec3::Y));
            q
        };
        let far = soft_box(
            v3(-w * 0.5, 0.0, -0.02),
            v3(w * 0.5, b - a, out - half * 0.2),
            0.0,
        );
        c.parts.push((
            m.shape_lods(lods(make(8), make(3), far, [50.0, 9.0]), STAFF),
            y0 + a,
        ));
    }
    c.parts.push(head);
    c
}

/// Block `w` by `h` by `d` standing on Y = 0 with a foot and a cap moulding, for pedestals.
pub(crate) fn pedestal(w: f64, h: f64, d: f64) -> PieceMesh {
    let k = h.min(w * 1.3).min(3.4);
    let mut p = vec![v2(0.055 * k, 0.0), v2(0.055 * k, 0.09 * k)];
    p.extend(s_curve(v2(0.05 * k, 0.095 * k), v2(0.0, 0.16 * k), false));
    p.push(v2(0.0, h - 0.135 * k));
    p.extend(s_curve(
        v2(0.005 * k, h - 0.13 * k),
        v2(0.045 * k, h - 0.075 * k),
        true,
    ));
    p.extend([
        v2(0.075 * k, h - 0.072 * k),
        v2(0.075 * k, h - 0.015 * k),
        v2(0.06 * k, h),
    ]);
    plan_solid(&rect(w * 0.5, d * 0.5), &soften(&p, 0.006))
}

/// Raised moulding `t` wide round a sunk field, `w` by `h`, middle at the origin, on Z = 0.
pub(crate) fn field(w: f64, h: f64, t: f64) -> PieceMesh {
    let k = t.min(0.4);
    let mut p = vec![v2(0.0, -0.01), v2(0.0, 0.18 * k), v2(-0.18 * k, 0.24 * k)];
    p.extend(s_curve(
        v2(-0.24 * k, 0.24 * k),
        v2(-0.80 * k, 0.06 * k),
        true,
    ));
    p.extend([v2(-k, 0.05 * k), v2(-k, -0.01)]);
    let f = |x: f64, y: f64| Frame {
        at: v3(x * w * 0.5, y * h * 0.5, 0.0),
        out: v3(x, y, 0.0),
        up: DVec3::Z,
    };
    crate::roman_arch::outward(run_profile(
        &p,
        &[f(1.0, -1.0), f(1.0, 1.0), f(-1.0, 1.0), f(-1.0, -1.0)],
        true,
    ))
}

/// Laurel wreath with a ribbon, radius `r`, on Z = 0.
pub(crate) fn wreath(m: &mut BuildingModel, r: f64) -> u32 {
    let mk = |n: usize, fine: usize| {
        let ring: Vec<DVec3> = (0..=n)
            .map(|i| {
                let a = TAU * i as f64 / n as f64;
                v3(a.cos() * r * 0.8, a.sin() * r * 0.8, r * 0.05)
            })
            .collect();
        let mut w = tube(&ring, r * 0.12, 6);
        if fine > 0 {
            for i in 0..22 {
                for (k, side) in [(0.0, 0.92), (0.5, 0.68), (0.25, 0.80)] {
                    let a = TAU * (f64::from(i) + k) / 22.0;
                    let up = if a.cos() < 0.0 { -1.0 } else { 1.0 };
                    let leaf = ball(
                        DVec3::ZERO,
                        v3(r * 0.055, r * 0.15, r * 0.055),
                        if fine > 1 { 6 } else { 3 },
                    );
                    let lean = (side - 0.8) * 3.2;
                    let t = DMat3::from_rotation_z(a + if up > 0.0 { -lean } else { PI + lean });
                    join(
                        &mut w,
                        &moved(
                            leaf,
                            t,
                            v3(
                                a.cos() * r * side,
                                a.sin() * r * side,
                                r * if k == 0.25 { 0.16 } else { 0.09 },
                            ),
                        ),
                    );
                }
            }
        }
        w
    };
    m.shape_lods(lods(mk(40, 2), mk(24, 1), mk(12, 0), [50.0, 14.0]), STAFF)
}

/// Garland hung over the width `w`, sagging by `drop`, thick in the middle, with tied ends. The
/// ends are at Y = 0 and it hangs on Z = 0.
pub(crate) fn garland(m: &mut BuildingModel, w: f64, drop: f64) -> u32 {
    let r = drop * 0.30;
    let at = |t: f64| v3(w * 0.5 * t, -drop * (1.0 - t * t), 0.0);
    let mk = |fine: usize| {
        let n = [5, 11, 17][fine];
        let mut g = PieceMesh::default();
        let line: Vec<DVec3> = (0..=8)
            .map(|i| at(f64::from(i) / 4.0 - 1.0) + DVec3::Z * r * 0.3)
            .collect();
        join(&mut g, &tube(&line, r * 0.55, 5));
        for i in 0..n {
            let t = (i as f64 + 0.5) / n as f64 * 2.0 - 1.0;
            let q = r * (1.0 - 0.45 * t.abs().powf(1.6));
            for (k, dy) in [(0, 0.55), (1, -0.45), (2, 0.05)] {
                let j = ((i * 7 + k * 5) % 11) as f64 / 11.0;
                let s = q * (0.50 + 0.22 * j);
                let p = at(t)
                    + v3(
                        q * (j - 0.5) * 0.8,
                        q * dy,
                        q * if k == 2 { 0.70 } else { 0.38 },
                    );
                join(
                    &mut g,
                    &ball(p, v3(s, s * (0.8 + 0.4 * j), s), [2, 4, 7][fine]),
                );
            }
        }
        for e in [-1.0, 1.0] {
            // knot and hanging end
            join(
                &mut g,
                &ball(
                    v3(e * w * 0.5, r * 0.1, r * 0.35),
                    DVec3::splat(r * 0.42),
                    [2, 4, 6][fine],
                ),
            );
            for (i, s) in [0.34, 0.40, 0.30, 0.18].into_iter().enumerate() {
                join(
                    &mut g,
                    &ball(
                        v3(e * w * 0.5, -drop * (0.22 + 0.2 * i as f64), r * 0.3),
                        v3(r * s, drop * 0.13, r * s),
                        [2, 4, 6][fine],
                    ),
                );
            }
        }
        g
    };
    m.shape_lods(lods(mk(2), mk(1), mk(0), [60.0, 16.0]), STAFF)
}

/// Shield with rolled edges `w` by `h`, middle at the origin on Z = 0.
pub(crate) fn cartouche(m: &mut BuildingModel, w: f64, h: f64) -> u32 {
    let mk = |fine: usize| {
        let n = [12, 24, 40][fine];
        let rows: Vec<Vec<DVec3>> = [
            (1.0, 0.0),
            (1.0, 0.10),
            (0.93, 0.15),
            (0.84, 0.12),
            (0.80, 0.07),
            (0.70, 0.10),
            (0.40, 0.17),
            (0.02, 0.20),
        ]
        .iter()
        .map(|&(s, z)| {
            (0..n)
                .map(|i| {
                    let a = TAU * i as f64 / n as f64;
                    // shield: broad above, drawn to a point below
                    let wide = 0.5
                        * w
                        * (1.0 - 0.28 * (-a.sin()).max(0.0).powi(2))
                        * (1.0 + 0.07 * (a * 4.0).cos());
                    v3(
                        a.cos() * wide * s,
                        a.sin() * h * 0.5 * s * (1.0 + 0.05 * (a * 3.0).sin()),
                        z * w,
                    )
                })
                .collect()
        })
        .collect();
        let mut c = skin(&rows, true);
        for (x, y, r) in [
            (-0.40, 0.42, 0.13),
            (0.40, 0.42, 0.13),
            (-0.42, -0.20, 0.10),
            (0.42, -0.20, 0.10),
            (0.0, 0.50, 0.12),
            (0.0, -0.48, 0.10),
        ] {
            // scrolls that hold the shield
            let turns: Vec<DVec3> = (0..=[6, 14, 26][fine])
                .map(|i| {
                    let t = i as f64 / [6, 14, 26][fine] as f64;
                    let a = t * 1.4 * TAU * if x < 0.0 { 1.0 } else { -1.0 } + FRAC_PI_2;
                    v3(
                        x * w + a.cos() * r * w * (1.0 - 0.75 * t),
                        y * h + a.sin() * r * w * (1.0 - 0.75 * t),
                        0.10 * w,
                    )
                })
                .collect();
            join(&mut c, &tube(&turns, w * 0.045, [4, 6, 8][fine]));
        }
        c
    };
    m.shape_lods(lods(mk(2), mk(1), mk(0), [60.0, 16.0]), STAFF)
}

// ---------------------------------------------------------------------------------------------
// Letters

/// Strokes of one Roman capital in a square 1 high: width, then lines `[x0, y0, x1, y1, thick]`
/// and arcs `[cx, cy, rx, ry, from, to]` in quarter turns.
fn capital_strokes(c: char) -> (f64, Vec<[f64; 5]>, Vec<[f64; 6]>) {
    let (t, h) = (0.075, 0.13);
    match c {
        'A' => (
            0.86,
            vec![
                [0.05, 0.0, 0.43, 1.0, t],
                [0.81, 0.0, 0.43, 1.0, h],
                [0.19, 0.34, 0.67, 0.34, t],
            ],
            vec![],
        ),
        'B' => (
            0.62,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.10, 0.965, 0.32, 0.965, t],
                [0.10, 0.53, 0.34, 0.53, t],
                [0.10, 0.035, 0.34, 0.035, t],
            ],
            vec![
                [0.32, 0.745, 0.21, 0.22, -1.0, 1.0],
                [0.34, 0.28, 0.24, 0.245, -1.0, 1.0],
            ],
        ),
        'C' => (0.86, vec![], vec![[0.48, 0.5, 0.42, 0.47, 0.55, 3.45]]),
        'D' => (
            0.84,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.10, 0.965, 0.34, 0.965, t],
                [0.10, 0.035, 0.34, 0.035, t],
            ],
            vec![[0.34, 0.5, 0.42, 0.465, -1.0, 1.0]],
        ),
        'E' => (
            0.58,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.10, 0.96, 0.54, 0.96, t],
                [0.10, 0.52, 0.48, 0.52, t],
                [0.10, 0.04, 0.56, 0.04, t],
            ],
            vec![],
        ),
        'F' => (
            0.55,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.10, 0.96, 0.53, 0.96, t],
                [0.10, 0.51, 0.46, 0.51, t],
            ],
            vec![],
        ),
        'G' => (
            0.90,
            vec![[0.80, 0.08, 0.80, 0.42, h]],
            vec![[0.48, 0.5, 0.42, 0.47, 0.55, 3.35]],
        ),
        'H' => (
            0.86,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.76, 0.0, 0.76, 1.0, h],
                [0.10, 0.52, 0.76, 0.52, t],
            ],
            vec![],
        ),
        'I' => (0.20, vec![[0.10, 0.0, 0.10, 1.0, h]], vec![]),
        'J' => (
            0.34,
            vec![[0.24, 0.12, 0.24, 1.0, h]],
            vec![[0.10, 0.12, 0.14, 0.12, 2.0, 4.0]],
        ),
        'K' => (
            0.74,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.12, 0.44, 0.62, 1.0, t],
                [0.28, 0.60, 0.70, 0.0, h],
            ],
            vec![],
        ),
        'L' => (
            0.58,
            vec![[0.10, 0.0, 0.10, 1.0, h], [0.10, 0.04, 0.56, 0.04, t]],
            vec![],
        ),
        'M' => (
            1.02,
            vec![
                [0.08, 0.0, 0.16, 1.0, t],
                [0.16, 1.0, 0.51, 0.06, h],
                [0.51, 0.06, 0.86, 1.0, t],
                [0.86, 1.0, 0.94, 0.0, h],
            ],
            vec![],
        ),
        'N' => (
            0.88,
            vec![
                [0.10, 0.0, 0.10, 1.0, t],
                [0.10, 1.0, 0.78, 0.0, h],
                [0.78, 0.0, 0.78, 1.0, t],
            ],
            vec![],
        ),
        'O' | 'Q' => (
            0.96,
            if c == 'Q' {
                vec![[0.50, 0.12, 0.92, -0.14, h]]
            } else {
                vec![]
            },
            vec![[0.48, 0.5, 0.42, 0.47, 0.0, 4.0]],
        ),
        'P' => (
            0.60,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.10, 0.965, 0.32, 0.965, t],
                [0.10, 0.47, 0.32, 0.47, t],
            ],
            vec![[0.32, 0.717, 0.22, 0.248, -1.0, 1.0]],
        ),
        'R' => (
            0.72,
            vec![
                [0.10, 0.0, 0.10, 1.0, h],
                [0.10, 0.965, 0.32, 0.965, t],
                [0.10, 0.49, 0.32, 0.49, t],
                [0.30, 0.49, 0.68, 0.0, h],
            ],
            vec![[0.32, 0.727, 0.22, 0.238, -1.0, 1.0]],
        ),
        'S' => (
            0.56,
            vec![[0.13, 0.69, 0.44, 0.33, h]],
            vec![
                [0.28, 0.75, 0.20, 0.215, 0.5, 2.3],
                [0.28, 0.25, 0.21, 0.215, -1.5, 0.35],
            ],
        ),
        'T' => (
            0.76,
            vec![[0.38, 0.0, 0.38, 1.0, h], [0.02, 0.96, 0.74, 0.96, t]],
            vec![],
        ),
        'U' => (
            0.82,
            vec![[0.10, 0.34, 0.10, 1.0, h], [0.72, 0.34, 0.72, 1.0, t]],
            vec![[0.41, 0.34, 0.31, 0.32, 2.0, 4.0]],
        ),
        'V' => (
            0.82,
            vec![[0.04, 1.0, 0.41, 0.0, h], [0.41, 0.0, 0.78, 1.0, t]],
            vec![],
        ),
        'W' => (
            1.18,
            vec![
                [0.04, 1.0, 0.32, 0.0, h],
                [0.32, 0.0, 0.59, 0.95, t],
                [0.59, 0.95, 0.86, 0.0, h],
                [0.86, 0.0, 1.14, 1.0, t],
            ],
            vec![],
        ),
        'X' => (
            0.78,
            vec![[0.05, 1.0, 0.73, 0.0, h], [0.05, 0.0, 0.73, 1.0, t]],
            vec![],
        ),
        'Y' => (
            0.76,
            vec![
                [0.38, 0.0, 0.38, 0.48, h],
                [0.38, 0.46, 0.04, 1.0, h],
                [0.38, 0.46, 0.72, 1.0, t],
            ],
            vec![],
        ),
        'Z' => (
            0.68,
            vec![
                [0.05, 0.96, 0.62, 0.96, t],
                [0.05, 0.04, 0.64, 0.04, t],
                [0.62, 0.96, 0.05, 0.04, h],
            ],
            vec![],
        ),
        _ => (0.34, vec![], vec![]),
    }
}

/// A word in raised Roman capitals `h` high, middle of its foot at the origin, on Z = 0.
pub(crate) fn letters(text: &str, h: f64, out: f64) -> PieceMesh {
    let gap = 0.13;
    let sets: Vec<_> = text.chars().map(capital_strokes).collect();
    let wide: f64 = sets.iter().map(|s| s.0 + gap).sum::<f64>() - gap;
    let mut m = PieceMesh::default();
    let mut x = -wide * 0.5;
    let bar = |a: DVec2, b: DVec2, wa: f64, wb: f64| {
        let n = (b - a).normalize_or(DVec2::Y).perp();
        let q = [
            a - n * wa * 0.5,
            b - n * wb * 0.5,
            b + n * wb * 0.5,
            a + n * wa * 0.5,
        ]
        .map(|p| p * h);
        let mut q = q.to_vec();
        if (q[1] - q[0]).perp_dot(q[2] - q[1]) < 0.0 {
            q.reverse();
        }
        plate(&q, -0.01, out, h * 0.012)
    };
    for (w, lines, arcs) in sets {
        for [x0, y0, x1, y1, t] in lines {
            join(&mut m, &bar(v2(x + x0, y0), v2(x + x1, y1), t, t));
            // serifs at the feet and heads of upright strokes
            if (x1 - x0).abs() < 0.45 && (y1 - y0).abs() > 0.4 {
                for (sx, sy) in [(x0, y0), (x1, y1)] {
                    if !(0.05..=0.95).contains(&sy) {
                        let y = if sy < 0.5 { 0.018 } else { 0.982 };
                        join(
                            &mut m,
                            &bar(
                                v2(x + sx - t * 0.95, y),
                                v2(x + sx + t * 0.95, y),
                                0.036,
                                0.036,
                            ),
                        );
                    }
                }
            }
        }
        for [cx, cy, rx, ry, a0, a1] in arcs {
            let n = ((a1 - a0).abs() * 6.0).ceil() as usize;
            let at = |i: usize| (a0 + (a1 - a0) * i as f64 / n as f64) * FRAC_PI_2;
            let ring: Vec<Vec<DVec3>> = [(0.5, -0.01), (0.5, out), (-0.5, out), (-0.5, -0.01)]
                .iter()
                .map(|&(s, z)| {
                    (0..=n)
                        .map(|i| {
                            let a = at(i);
                            // thick on the sides, thin above and below
                            let t = 0.075 + 0.06 * a.cos().abs();
                            v3(
                                (x + cx + (rx - t * 0.4 + s * t) * a.cos()) * h,
                                (cy + (ry - 0.03 + s * t * 0.9) * a.sin()) * h,
                                z,
                            )
                        })
                        .collect()
                })
                .collect();
            join(&mut m, &crate::roman_arch::outward(skin(&ring, false)));
        }
        x += w + gap;
    }
    m
}

/// [`letters`], made smaller where the word is wider than `room`; sits on the middle of `h`.
pub(crate) fn letters_in(text: &str, h: f64, out: f64, room: f64) -> PieceMesh {
    let t = letters(text, h, out);
    let wide = t
        .vertices
        .iter()
        .map(|v| f64::from(v.pos[0].abs()))
        .fold(0.0, f64::max)
        * 2.0;
    if wide <= room {
        return t;
    }
    let k = room / wide;
    shifted(letters(text, h * k, out), DVec3::Y * h * (1.0 - k) * 0.5)
}

// ---------------------------------------------------------------------------------------------
// Walls and openings

/// Staff sheets on a wall in the plane `z`, facing +Z, round the holes `[x0, x1, y0, y1]`. Each
/// sheet is about `size` wide and high.
pub(crate) fn sheets(
    m: &mut BuildingModel,
    x: [f64; 2],
    y: [f64; 2],
    z: f64,
    thick: f64,
    holes: &[[f64; 4]],
    size: DVec2,
    edge: f64,
) {
    use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, ashlar};
    let face = Face::Flat {
        origin: v3(x[0], 0.0, z),
        out: DVec3::Z,
    };
    let holes: Vec<Hole> = holes
        .iter()
        .map(|h| Hole {
            u: [h[0] - x[0], h[1] - x[0]],
            y: [h[2], h[3]],
        })
        .collect();
    let s = AshlarSpec {
        thick,
        course: size.y,
        length: size.x,
        edge,
        stuff: STAFF,
    };
    ashlar(
        m,
        &mut Blocks::default(),
        &face,
        [0.0, x[1] - x[0]],
        y,
        &holes,
        &s,
    );
}

/// Wall round a round arch in the plane `z`: the arch springs at `spring` with the radius `r`
/// about `cx`; the opening goes down to `y[0]`. Bands of sheets follow the back of the moulded
/// ring, which is `ring` wide; 0 leaves the ring out.
pub(crate) fn arch_wall(
    m: &mut BuildingModel,
    x: [f64; 2],
    y: [f64; 2],
    z: f64,
    thick: f64,
    cx: f64,
    spring: f64,
    r: f64,
    ring: f64,
    stones: u32,
) {
    use crate::roman_arch::{ArchRing, Cell, arch_ring};
    let big = r + ring;
    let cell = Cell::flat(v3(x[0], 0.0, z), v3(x[1], 0.0, z));
    if spring > y[0] + 0.01 {
        for q in [[x[0], cx - r], [cx + r, x[1]]] {
            if q[1] - q[0] > 0.02 {
                sheets(m, q, [y[0], spring], z, thick, &[], v2(2.2, 1.5), 0.003);
            }
        }
    }
    // spandrels: one casting for each side of the arch and the band over the crown
    let top = spring + big;
    let n = 20;
    for s in [-1.0, 1.0] {
        let edge = if s < 0.0 { cx - x[0] } else { x[1] - cx };
        let mut p: Vec<DVec2> = (0..=n)
            .map(|i| {
                let a = FRAC_PI_2 * f64::from(i) / f64::from(n);
                v2(cx + s * big * a.cos(), spring + big * a.sin())
            })
            .collect();
        p.push(v2(cx, y[1].min(top + 0.4)));
        p.push(v2(cx + s * edge, y[1].min(top + 0.4)));
        if edge > big + 1e-3 {
            p.push(v2(cx + s * edge, spring));
        } else if edge < big - 1e-3 {
            // the ring is cut off by the neighbour: start where it leaves the edge
            let a = (edge / big).clamp(0.0, 1.0).acos();
            p.retain(|q| (q.x - cx).abs() <= edge + 1e-9);
            p.insert(0, v2(cx + s * edge, spring + big * a.sin()));
        }
        p.dedup_by(|a, b| a.distance(*b) < 1e-6);
        let twice: f64 = (0..p.len())
            .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
            .sum();
        if twice < 0.0 {
            p.reverse();
        }
        m.once(shifted(plate(&p, -thick, 0.0, 0.002), DVec3::Z * z), STAFF);
    }
    if y[1] > top + 0.42 {
        sheets(m, x, [top + 0.4, y[1]], z, thick, &[], v2(2.4, 1.5), 0.003);
    }
    if ring > 0.0 {
        let s = ArchRing {
            moulded: true,
            wear: 0.0,
            ..ArchRing::new(2.0 * r, ring, stones)
        };
        arch_ring(m, &cell, cx - x[0], spring, [-thick, 0.0], &s, STAFF);
    }
}

/// Iron or timber sash with glass filling a rectangle, bars `nx` by `ny`, middle of the foot at
/// `at`, facing +Z.
pub(crate) fn sash(
    m: &mut BuildingModel,
    at: DVec3,
    w: f64,
    h: f64,
    n: [u32; 2],
    bar: f64,
    arched: bool,
) {
    let bears = m.bears;
    m.bears = false;
    let top = |x: f64| {
        if arched {
            h - w * 0.5 + ((w * 0.5).powi(2) - x * x).max(0.0).sqrt()
        } else {
            h
        }
    };
    let mut p = PieceMesh::default();
    for i in 0..=n[0] {
        let x = -w * 0.5 + w * f64::from(i) / f64::from(n[0]);
        let t = if i == 0 || i == n[0] { bar * 1.6 } else { bar };
        let x = x.clamp(-w * 0.5 + t * 0.5, w * 0.5 - t * 0.5);
        join(
            &mut p,
            &soft_box(
                v3(x - t * 0.5, 0.0, -0.05),
                v3(x + t * 0.5, top(x).max(0.1), 0.05),
                0.006,
            ),
        );
    }
    for j in 0..=n[1] {
        let y = h * f64::from(j) / f64::from(n[1]);
        let t = if j == 0 || j == n[1] { bar * 1.6 } else { bar };
        let y = y.clamp(t * 0.5, h - t * 0.5);
        let half = if arched && y > h - w * 0.5 {
            ((w * 0.5).powi(2) - (y - h + w * 0.5).powi(2))
                .max(0.0)
                .sqrt()
        } else {
            w * 0.5
        };
        if half > bar {
            join(
                &mut p,
                &soft_box(
                    v3(-half, y - t * 0.5, -0.04),
                    v3(half, y + t * 0.5, 0.04),
                    0.006,
                ),
            );
        }
    }
    let k = 14;
    let mut o = vec![v2(-w * 0.5, 0.0), v2(w * 0.5, 0.0)];
    if arched {
        let c = v2(0.0, h - w * 0.5);
        o.extend((0..=k).map(|i| {
            let a = PI * f64::from(i) / f64::from(k);
            c + v2(a.cos(), a.sin()) * w * 0.5
        }));
        let arc: Vec<DVec3> = (0..=k)
            .map(|i| {
                let a = PI * f64::from(i) / f64::from(k);
                v3(
                    a.cos() * (w * 0.5 - bar * 0.7),
                    c.y + a.sin() * (w * 0.5 - bar * 0.7),
                    0.0,
                )
            })
            .collect();
        join(&mut p, &tube(&arc, bar * 0.8, 6));
    } else {
        o.extend([v2(w * 0.5, h), v2(-w * 0.5, h)]);
    }
    m.once(shifted(p, at), Stuff::PaintedWood);
    m.once(shifted(plate(&o, -0.006, 0.006, 0.0), at), Stuff::Glass);
    m.bears = bears;
}

/// Adds the shapes of `part` once and its pieces at each place, turned about the vertical.
pub(crate) fn repeat(m: &mut BuildingModel, part: &BuildingModel, places: &[(DVec3, f64)]) {
    let base = m.shapes.len() as u32;
    m.shapes.extend_from_slice(&part.shapes);
    for &(at, yaw) in places {
        let t = DMat3::from_rotation_y(yaw);
        let first = m.pieces.len() as u32;
        for p in &part.pieces {
            let c = [0, 1, 2, 3].map(|k| {
                let v = t * DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
                if k == 3 { v + at } else { v }
            });
            let seed = (first ^ p.seed).wrapping_mul(0x9e37_79b1);
            m.pieces.push(ModelPiece {
                m: [0, 1, 2].map(|r| c.map(|v| v[r] as f32)),
                shape: base + p.shape,
                seed,
                storey: m.storey,
                ..*p
            });
        }
        m.contacts.extend(
            part.contacts
                .iter()
                .map(|c| crate::building_model::Contact {
                    a: first + c.a,
                    b: first + c.b,
                    point: t * c.point + at,
                    normal: t * c.normal,
                    area: c.area,
                }),
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Things that stand about

/// Shallow staff vase `r` wide with an agave, standing on Y = 0.
pub(crate) fn agave_pot(m: &mut BuildingModel, r: f64) -> Vec<(u32, f64)> {
    let p = [
        (0.0, 0.0),
        (0.52, 0.0),
        (0.54, 0.10),
        (0.40, 0.16),
        (0.42, 0.22),
        (0.72, 0.36),
        (0.90, 0.62),
        (0.94, 0.80),
        (1.04, 0.84),
        (1.06, 0.94),
        (0.98, 0.97),
        (0.88, 0.93),
        (0.0, 0.88),
    ]
    .map(|(x, y)| v2(x * r, y * r));
    let pot = m.shape_lods(
        lods(turned(&p, 40), turned(&p, 20), turned(&p, 10), [60.0, 15.0]),
        STAFF,
    );
    let mut g = PieceMesh::default();
    for i in 0..26 {
        let a = f64::from(i) * 2.399_963;
        let t = f64::from(i) / 26.0;
        let (len, lean) = (r * (1.9 - 0.35 * t), 1.05 - 0.85 * t);
        let w = r * 0.17;
        let rows: Vec<Vec<DVec3>> = (0..=8)
            .map(|k| {
                let s = f64::from(k) / 8.0;
                let half = w * (0.55 + 1.5 * s * (1.0 - s)) * (1.0 - s.powi(3));
                // rises, then the outer ones bend over
                let (y, o) = (
                    len * s * lean.cos() - r * 0.5 * lean * s * s * s,
                    len * s * lean.sin() + r * 0.10,
                );
                [(-half, 0.35), (0.0, 0.0), (half, 0.35), (0.0, -0.18)]
                    .map(|(x, c)| v3(x, y + half.abs().max(0.002) * c, o - w * c * 0.6))
                    .to_vec()
            })
            .collect();
        join(
            &mut g,
            &moved(
                crate::roman_arch::outward(skin(&rows, true)),
                DMat3::from_rotation_y(a),
                DVec3::Y * r * 0.80,
            ),
        );
    }
    let g = m.shape(g, Stuff::Thatch);
    vec![(pot, 0.0), (g, 0.0)]
}

pub(crate) fn put(m: &mut BuildingModel, parts: &[(u32, f64)], at: DVec3, yaw: f64) {
    for &(s, y) in parts {
        m.stand(s, at + DVec3::Y * y, yaw);
    }
}

/// Cast-iron lamp post with one gas-shaped arc globe, about `h` high.
pub(crate) fn lamp_post(m: &mut BuildingModel, h: f64) -> Vec<(u32, f64)> {
    let k = h / 5.2;
    let p: Vec<DVec2> = [
        (0.30, 0.0),
        (0.30, 0.14),
        (0.25, 0.18),
        (0.19, 0.42),
        (0.21, 0.50),
        (0.14, 0.60),
        (0.11, 0.95),
        (0.13, 1.0),
        (0.085, 1.08),
        (0.075, 2.2),
        (0.10, 2.25),
        (0.075, 2.32),
        (0.062, 3.55),
        (0.10, 3.60),
        (0.10, 3.68),
        (0.06, 3.76),
        (0.17, 3.98),
        (0.18, 4.04),
        (0.06, 4.05),
    ]
    .iter()
    .map(|&(x, y)| v2(x * k, y * k))
    .collect();
    let mut post = turned(&p, 16);
    for i in 0..4 {
        let a = TAU * (f64::from(i) + 0.5) / 4.0;
        let q: Vec<DVec3> = [(0.16, 4.03), (0.25, 4.25), (0.26, 4.5), (0.22, 4.72)]
            .map(|(r, y)| v3(a.cos() * r * k, y * k, a.sin() * r * k))
            .to_vec();
        join(&mut post, &tube(&q, 0.016 * k, 5));
    }
    let hat: Vec<DVec2> = [
        (0.0, 4.70),
        (0.30, 4.70),
        (0.31, 4.76),
        (0.22, 4.86),
        (0.13, 5.02),
        (0.15, 5.06),
        (0.05, 5.10),
        (0.03, 5.2),
        (0.0, 5.2),
    ]
    .iter()
    .map(|&(x, y)| v2(x * k, y * k))
    .collect();
    join(&mut post, &turned(&hat, 14));
    let globe: Vec<DVec2> = (0..=10)
        .map(|i| {
            let a = PI * (f64::from(i) / 10.0 - 0.5);
            v2(
                a.cos() * 0.17 * k * (1.0 + 0.2 * a.sin()),
                (4.36 + 0.32 * a.sin()) * k,
            )
        })
        .collect();
    vec![
        (m.shape(post, Stuff::CastIron), 0.0),
        (m.shape(turned(&globe, 14), Stuff::Marble), 0.0),
    ]
}

/// Flagstaff `h` high with a gilt ball, and a flag `w` wide blowing towards +X. The colours of the
/// flag go by the tint: 1 the 44-star flag, 2 to 5 plain banners.
pub(crate) fn flag(m: &mut BuildingModel, at: DVec3, h: f64, w: f64, colours: f32, blow: f64) {
    let bears = m.bears;
    let tint = m.tint;
    m.bears = false;
    let r = (h * 0.007).max(0.035);
    let mut p = turned(
        &[
            v2(0.0, 0.0),
            v2(r * 1.8, 0.0),
            v2(r * 1.6, r * 4.0),
            v2(r, r * 5.0),
            v2(r * 0.6, h),
            v2(0.0, h),
        ],
        10,
    );
    join(&mut p, &ball(DVec3::Y * (h + r), DVec3::splat(r * 1.9), 7));
    m.once(shifted(p, at), Stuff::PaintedWood);
    let (nx, ny) = (28, 14);
    let hoist = w * 0.56;
    let mut rows: Vec<Vec<DVec3>> = Vec::new();
    for j in 0..=ny {
        let v = f64::from(j) / f64::from(ny);
        rows.push(
            (0..=nx)
                .map(|i| {
                    let u = f64::from(i) / f64::from(nx);
                    let wave = (u * 9.0 + v * 1.5 + at.x * 0.7 + at.z).sin() * 0.055 * w * u.sqrt()
                        + (u * 17.0 - v * 3.0 + at.z).sin() * 0.015 * w * u;
                    // a light wind: the fly end hangs
                    v3(
                        u * w * 0.86,
                        h - hoist * (1.0 - v) - 0.05 - u.powf(1.5) * w * 0.30,
                        wave,
                    )
                })
                .collect(),
        );
    }
    let mut f = skin(&rows, false);
    for (k, v) in f.vertices.iter_mut().enumerate() {
        let _ = k;
        // colours are painted by where a point lies on the cloth
        let u = f64::from(v.pos[0]) / (w * 0.86);
        let y = f64::from(v.pos[1]) + u.max(0.0).powf(1.5) * w * 0.30 - h + 0.05 + hoist;
        v.uv = [u as f32, (y / hoist) as f32];
    }
    let mut back = f.clone();
    for v in &mut back.vertices {
        v.normal = v.normal.map(|n| -n);
        v.pos[2] -= 0.004;
    }
    back.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    join(&mut f, &back);
    m.tint = colours;
    let s = m.shape(f, Stuff::Cloth);
    m.stand(s, at + v3(r, 0.0, 0.0), blow);
    m.tint = tint;
    m.bears = bears;
}

#[cfg(test)]
pub(crate) fn assert_no_loose_pieces(name: &str, m: &BuildingModel, ground: f64) {
    // pieces whose boxes come within 3 cm count as touching; everything must hang together with
    // something that stands on the ground
    let b = m.boxes();
    let ext: Vec<(DVec3, DVec3)> = b
        .iter()
        .map(|b| {
            let r = b.axes[0].abs() * b.half.x
                + b.axes[1].abs() * b.half.y
                + b.axes[2].abs() * b.half.z
                + DVec3::splat(0.015);
            (b.center - r, b.center + r)
        })
        .collect();
    let mut grid: std::collections::HashMap<[i64; 3], Vec<u32>> = std::collections::HashMap::new();
    let c = 4.0;
    for (i, (lo, hi)) in ext.iter().enumerate() {
        let (a, z) = (
            (*lo / c).floor().as_i64vec3(),
            (*hi / c).floor().as_i64vec3(),
        );
        for x in a.x..=z.x {
            for y in a.y..=z.y {
                for w in a.z..=z.z {
                    grid.entry([x, y, w]).or_default().push(i as u32);
                }
            }
        }
    }
    let mut seen = vec![false; ext.len()];
    let mut todo: Vec<u32> = Vec::new();
    for (i, (lo, _)) in ext.iter().enumerate() {
        if lo.y < ground + 0.1 {
            seen[i] = true;
            todo.push(i as u32);
        }
    }
    while let Some(i) = todo.pop() {
        let (lo, hi) = ext[i as usize];
        let (a, z) = ((lo / c).floor().as_i64vec3(), (hi / c).floor().as_i64vec3());
        for x in a.x..=z.x {
            for y in a.y..=z.y {
                for w in a.z..=z.z {
                    for &j in grid.get(&[x, y, w]).into_iter().flatten() {
                        let (l, h) = ext[j as usize];
                        if !seen[j as usize] && lo.cmple(h).all() && l.cmple(hi).all() {
                            seen[j as usize] = true;
                            todo.push(j);
                        }
                    }
                }
            }
        }
    }
    let loose: Vec<_> = (0..seen.len())
        .filter(|&i| !seen[i])
        .map(|i| (b[i].center, b[i].half, b[i].stuff))
        .collect();
    // one example of each size, so that a failure shows every kind at once
    let mut kinds: Vec<_> = Vec::new();
    for l in &loose {
        if !kinds
            .iter()
            .any(|k: &(DVec3, DVec3, Stuff)| k.1.distance(l.1) < 0.01)
        {
            kinds.push(*l);
        }
    }
    assert!(
        loose.is_empty(),
        "{name}: {} loose pieces, such as {:.2?}",
        loose.len(),
        &kinds[..kinds.len().min(12)]
    );
}
