// SPDX-License-Identifier: MPL-2.0
//! Parts that the ordinary street fronts of London, Paris and Berlin share
//! (`foreplay-polyamour::city_street`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Facades stand on `z = 0` and look along +Z, with `x` to the right seen from the street and Y up
//! from the pavement. Every function places separate pieces: a casement is a frame, two leaves,
//! glazing bars and panes; a moulding is cut into stones a mason could lift.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, plate, soft_box, tube};
use crate::classical::{Frame, run_profile};
use bevy_math::{DMat3, DVec2, DVec3};

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Small repeatable random numbers from a seed.
#[derive(Clone, Copy, Debug)]
pub struct Dice(pub u32);

impl Dice {
    pub fn next(&mut self) -> f64 {
        let x = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        self.0 = x;
        let h = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
        f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
    }
    pub fn span(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
    /// Index below `n`.
    pub fn pick(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n.saturating_sub(1))
    }
}

/// Straight moulding along X from `x0` to `x1` at height `y`, standing on the facade plane `z`,
/// cut into stones about `stone` long. The profile is `(out, up)`.
pub fn moulding(m: &mut BuildingModel, profile: &[DVec2], x: [f64; 2], y: f64, z: f64, stone: f64, stuff: Stuff) {
    let len = x[1] - x[0];
    if len < 0.02 {
        return;
    }
    let n = (len / stone).round().max(1.0);
    let l = len / n;
    let f = |x: f64| Frame { at: v3(x, 0.0, 0.0), out: DVec3::Z, up: DVec3::Y };
    let shape = m.shape(run_profile(profile, &[f(0.0005), f(l - 0.0005)], false), stuff);
    for i in 0..n as usize {
        m.stand(shape, v3(x[0] + l * i as f64, y, z), 0.0);
    }
}

/// Parts of a French casement window filling an opening `w` by `h`, standing on its sill line at
/// the origin and set `back` into the wall (negative `z`). Two leaves of `rows` panes each, a fixed
/// transom light over them when the opening is tall.
pub fn casement(w: f64, h: f64, rows: u32, back: f64) -> Vec<(Stuff, PieceMesh)> {
    let (mut wood, mut glass) = (PieceMesh::default(), PieceMesh::default());
    let (fr, z0, z1) = (0.06, back - 0.07, back);
    let bx = |a: DVec3, b: DVec3| soft_box(a, b, 0.004);
    // frame
    join(&mut wood, &bx(v3(-w * 0.5, 0.0, z0), v3(-w * 0.5 + fr, h, z1)));
    join(&mut wood, &bx(v3(w * 0.5 - fr, 0.0, z0), v3(w * 0.5, h, z1)));
    join(&mut wood, &bx(v3(-w * 0.5 + fr, h - fr, z0), v3(w * 0.5 - fr, h, z1)));
    join(&mut wood, &bx(v3(-w * 0.5 + fr, 0.0, z0 - 0.01), v3(w * 0.5 - fr, 0.05, z1 + 0.01)));
    let transom = if h > 2.2 { (h * 0.18).clamp(0.4, 0.7) } else { 0.0 };
    let top = h - fr - transom;
    if transom > 0.0 {
        join(&mut wood, &bx(v3(-w * 0.5 + fr, top - 0.03, z0 - 0.01), v3(w * 0.5 - fr, top + 0.04, z1 + 0.01)));
        join(&mut glass, &bx(v3(-w * 0.5 + fr, top + 0.04, z0 + 0.03), v3(w * 0.5 - fr, h - fr, z0 + 0.036)));
        join(&mut wood, &bx(v3(-0.016, top + 0.04, z0 + 0.02), v3(0.016, h - fr, z0 + 0.05)));
    }
    // two leaves, slightly proud of the frame, meeting on a moulded central post
    let (lw, st, rail) = ((w - 2.0 * fr) * 0.5, 0.055, 0.075);
    for side in [-1.0, 1.0] {
        let (xa, xb) = if side < 0.0 { (-w * 0.5 + fr, 0.0) } else { (0.0, w * 0.5 - fr) };
        let (ya, yb) = (0.05, top - 0.03);
        let zl = [z0 + 0.01, z0 + 0.055];
        join(&mut wood, &bx(v3(xa, ya, zl[0]), v3(xa + st, yb, zl[1])));
        join(&mut wood, &bx(v3(xb - st, ya, zl[0]), v3(xb, yb, zl[1])));
        // bottom rail with a small panel, top rail
        let panel = if h > 1.8 { 0.32 } else { 0.0 };
        join(&mut wood, &bx(v3(xa + st, ya, zl[0]), v3(xb - st, ya + rail + panel, zl[1] - 0.012)));
        join(&mut wood, &bx(v3(xa + st, yb - rail * 0.8, zl[0]), v3(xb - st, yb, zl[1])));
        let (gy0, gy1) = (ya + rail + panel, yb - rail * 0.8);
        let n = rows.max(1);
        for k in 1..n {
            let y = gy0 + (gy1 - gy0) * f64::from(k) / f64::from(n);
            join(&mut wood, &bx(v3(xa + st, y - 0.014, zl[0] + 0.008), v3(xb - st, y + 0.014, zl[1] - 0.008)));
        }
        join(&mut glass, &bx(v3(xa + st, gy0, zl[0] + 0.02), v3(xb - st, gy1, zl[0] + 0.026)));
        let _ = lw;
    }
    join(&mut wood, &bx(v3(-0.022, 0.05, z0 + 0.05), v3(0.022, top - 0.03, z0 + 0.075)));
    vec![(Stuff::PaintedWood, wood), (Stuff::Glass, glass)]
}

/// Shapes of one kind of window, ready to place many times.
#[derive(Clone, Debug, Default)]
pub struct Kit(pub Vec<(u32, DVec3)>);

impl Kit {
    pub fn add(&mut self, m: &mut BuildingModel, parts: Vec<(Stuff, PieceMesh)>, at: DVec3) {
        for (s, p) in parts {
            if !p.indices.is_empty() {
                self.0.push((m.shape(p, s), at));
            }
        }
    }
    /// Places the parts at `at` on a facade that looks along +Z; none of them bears load.
    pub fn put(&self, m: &mut BuildingModel, at: DVec3) {
        let b = m.bears;
        m.bears = false;
        for &(s, o) in &self.0 {
            m.place(s, at + o, DMat3::IDENTITY, DVec3::ONE);
        }
        m.bears = b;
    }
}

/// Chimney pot of fired clay, `h` high, standing on its foot at the origin.
pub fn chimney_pot(h: f64, r: f64) -> PieceMesh {
    let p = [
        v2(r * 1.05, 0.0),
        v2(r * 1.05, h * 0.08),
        v2(r * 0.88, h * 0.12),
        v2(r * 0.80, h * 0.70),
        v2(r * 0.86, h * 0.86),
        v2(r * 0.94, h * 0.90),
        v2(r * 0.94, h * 0.97),
        v2(r * 0.70, h),
        v2(r * 0.66, h * 0.9),
    ];
    lathe(&p, DVec3::ZERO, 14)
}

/// Rail of round bars between posts, with a flat handrail: a plain iron railing panel from
/// `x = 0` to `len`.
pub fn bar_railing(len: f64, h: f64, pitch: f64) -> PieceMesh {
    let mut m = soft_box(v3(0.0, h - 0.035, -0.022), v3(len, h, 0.022), 0.006);
    join(&mut m, &soft_box(v3(0.0, 0.04, -0.012), v3(len, 0.07, 0.012), 0.003));
    let n = (len / pitch).round().max(1.0) as usize;
    for i in 0..=n {
        let x = len * i as f64 / n as f64;
        join(&mut m, &tube(&[v3(x, 0.0, 0.0), v3(x, h - 0.035, 0.0)], 0.008, 6));
    }
    m
}

/// Shop front glass with a painted timber frame (`Stuff::Timber`) filling `w` by `h` set `back` into the wall: a stall
/// riser, two big lights and a fascia board on top.
pub fn shop_front(w: f64, h: f64, back: f64) -> Vec<(Stuff, PieceMesh)> {
    let (mut wood, mut glass) = (PieceMesh::default(), PieceMesh::default());
    let z = back;
    let bx = |a: DVec3, b: DVec3| soft_box(a, b, 0.006);
    join(&mut wood, &bx(v3(-w * 0.5, 0.0, z - 0.12), v3(w * 0.5, 0.55, z)));
    join(&mut wood, &bx(v3(-w * 0.5, h - 0.5, z - 0.12), v3(w * 0.5, h, z + 0.02)));
    join(&mut wood, &bx(v3(-w * 0.5, 0.55, z - 0.1), v3(-w * 0.5 + 0.09, h - 0.5, z)));
    join(&mut wood, &bx(v3(w * 0.5 - 0.09, 0.55, z - 0.1), v3(w * 0.5, h - 0.5, z)));
    join(&mut wood, &bx(v3(-0.04, 0.55, z - 0.1), v3(0.04, h - 0.5, z)));
    join(&mut wood, &bx(v3(-w * 0.5 + 0.09, h - 0.95, z - 0.1), v3(w * 0.5 - 0.09, h - 0.9, z)));
    join(&mut glass, &bx(v3(-w * 0.5 + 0.09, 0.55, z - 0.07), v3(w * 0.5 - 0.09, h - 0.5, z - 0.064)));
    vec![(Stuff::Timber, wood), (Stuff::Glass, glass)]
}

/// Flat outline in the XY plane turned into a slab `t` thick behind `z = 0`.
pub fn slab(outline: &[DVec2], t: f64, bevel: f64) -> PieceMesh {
    plate(outline, -t, 0.0, bevel)
}
