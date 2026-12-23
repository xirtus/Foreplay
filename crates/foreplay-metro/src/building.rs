// SPDX-License-Identifier: MPL-2.0
//! The buildings over the line: cast-iron fronts, brick lofts and tenements with fire escapes, as
//! they were put up between about 1860 and 1910. Each stands with its front along X from 0 to its
//! width, facing +Z, the pavement at y = 0 and its yard at z = -depth.
//!
//! No real building is copied; the shops are our own.

use crate::framing::{self, Shaft};
use crate::goods::{self, SHOPS};
use crate::letters::{cut, width};
use crate::works::{Coat, Finish as F, Works, coat, luck, moved, pierced};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_openings::{OpeningHead, WallFrame, opening_outline};
use foreplay_polyamour::building_pieces::{BrickBond, PieceMesh, WallCover, WallCoverSpec};
use foreplay_polyamour::brickwork::{self, Hand};
use foreplay_polyamour::building_trim::{TrimPart, cornice_profile, frame_ring, join, lathe, plate, sash_window, scroll_bracket, soft_box, sweep, tube, window_sill};
use foreplay_polyamour::iron_glass::{Rolled, bar};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Painted iron columns and windows from pavement to cornice.
    Iron,
    /// Brick piers and wide windows.
    Loft,
    /// Narrow windows under carved hoods, fire escapes down the front.
    Tenement,
}

/// What a side of a building meets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The house next door.
    Party,
    /// A street, so it is dressed like the front.
    Street,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BuildingSpec {
    pub style: Style,
    pub width: f64,
    pub depth: f64,
    /// With the shop.
    pub storeys: usize,
    /// Iron, or brick.
    pub wall: Vec3,
    /// Cornices, sills and window hoods.
    pub trim: Vec3,
    /// Window frames.
    pub sash: Vec3,
    /// Its sign, and what it sells.
    pub shop: (&'static str, goods::Trade),
    pub left: Side,
    pub right: Side,
    pub seed: u32,
}

impl BuildingSpec {
    /// A building picked by its number for a lot of this size.
    #[must_use]
    pub fn pick(seed: u32, width: f64, depth: f64) -> Self {
        let r = |k: u32| luck(seed, 400 + k);
        let style = match (r(0) * 10.0) as u32 {
            0..=3 => Style::Iron,
            4..=6 => Style::Loft,
            _ if width < 10.5 => Style::Tenement,
            _ => Style::Loft,
        };
        let pick = |list: &[[f32; 3]], k| Vec3::from(list[(r(k) * list.len() as f64 * 0.9999) as usize]);
        let (wall, trim) = if style == Style::Iron {
            let c = pick(&[[0.62, 0.58, 0.47], [0.72, 0.71, 0.66], [0.30, 0.36, 0.36], [0.44, 0.27, 0.20], [0.19, 0.26, 0.22], [0.52, 0.50, 0.44], [0.33, 0.40, 0.48]], 1);
            (c, c)
        } else {
            (
                pick(&[[0.34, 0.105, 0.060], [0.30, 0.13, 0.085], [0.40, 0.20, 0.115], [0.26, 0.085, 0.055], [0.46, 0.34, 0.20]], 1),
                pick(&[[0.42, 0.36, 0.28], [0.22, 0.12, 0.08], [0.50, 0.47, 0.40], [0.10, 0.15, 0.13]], 2),
            )
        };
        Self {
            style,
            width,
            depth,
            storeys: 5 + (r(3) * 2.4) as usize - usize::from(width < 8.0 && r(4) > 0.6),
            wall,
            trim,
            sash: pick(&[[0.05, 0.05, 0.05], [0.06, 0.11, 0.09], [0.45, 0.42, 0.35], [0.12, 0.05, 0.04]], 5),
            shop: SHOPS[seed as usize % SHOPS.len()],
            left: Side::Party,
            right: Side::Party,
            seed,
        }
    }

    /// Height of every floor, and of the roof last.
    #[must_use]
    pub fn floors(&self) -> Vec<f64> {
        let (shop, first, last) = match self.style {
            Style::Iron => (4.7, 4.1, 3.5),
            Style::Loft => (4.5, 3.9, 3.4),
            Style::Tenement => (3.8, 3.25, 3.0),
        };
        let mut y = shop + 0.35 * luck(self.seed, 420);
        let mut out = vec![0.0, y];
        for i in 1..self.storeys {
            let t = (i - 1) as f64 / (self.storeys as f64 - 1.0).max(1.0);
            y += first + (last - first) * t;
            out.push(y);
        }
        out
    }

    /// Where the shop ends and the back room begins.
    fn shop_back(&self) -> f64 {
        -(self.depth * 0.42).min(8.0)
    }

    /// The way of the stairs through all floors, along the left wall behind the shop.
    fn stairs(&self) -> Shaft {
        let z = self.shop_back() - 0.35;
        [THICK + 0.02, THICK + 2.02, (z - 4.5).max(-self.depth + THICK + 0.05), z]
    }

    #[must_use]
    pub fn height(&self) -> f64 {
        self.floors()[self.storeys]
    }
}

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn of(finish: F, color: Vec3) -> Coat {
    Coat { finish, color }
}

/// The cheap brick of side walls behind an iron front.
fn common_brick(seed: u32) -> Vec3 {
    let t = luck(seed, 590) as f32;
    Vec3::new(0.24, 0.105, 0.070).lerp(Vec3::new(0.25, 0.19, 0.13), t * t)
}

/// A sash window ready to stand in many openings of one size.
struct Window {
    wood: u32,
    glass: u32,
    size: DVec2,
}

impl Window {
    fn new(w: &mut Works, size: DVec2, head: OpeningHead, panes: [u32; 2], back: f64) -> Self {
        let mut ids = [0; 2];
        for (part, m) in sash_window(size.x, size.y, head, panes, back) {
            match part {
                TrimPart::Glass => ids[1] = w.shape(m, F::OldGlass),
                _ => ids[0] = w.shape(m, F::IronFront),
            }
        }
        Self { wood: ids[0], glass: ids[1], size }
    }

    /// Stands it with the middle of its foot at `at`, with what the people inside hung behind it.
    fn put(&self, w: &mut Works, at: DVec3, sash: Vec3, seed: u32) {
        w.stand(self.wood, of(F::IronFront, sash), at, 0.0);
        w.stand(self.glass, coat(F::OldGlass, 1.0, 1.0, 1.0), at, 0.0);
        let r = |k: u32| luck(seed, 440 + k);
        let (a, h, z) = (self.size.x * 0.5 - 0.04, self.size.y, at.z - 0.34);
        if r(0) > 0.45 {
            // a roller blind, pulled down by some
            let long = h * (0.12 + 0.55 * r(1) * r(2));
            let c = [[0.62, 0.57, 0.45], [0.70, 0.69, 0.64], [0.32, 0.36, 0.28]][(r(3) * 2.99) as usize];
            w.block(v(at.x - a, at.y + h - long, z), v(at.x + a, at.y + h, z + 0.004), 0.001, of(F::Cloth, Vec3::from(c)));
            w.block(v(at.x - a, at.y + h - long - 0.02, z - 0.008), v(at.x + a, at.y + h - long + 0.005, z + 0.012), 0.004, coat(F::Wood, 0.30, 0.20, 0.11));
        } else if r(0) > 0.22 {
            // curtains drawn back
            let c = [[0.55, 0.50, 0.42], [0.38, 0.10, 0.08], [0.12, 0.20, 0.26], [0.66, 0.65, 0.60]][(r(4) * 3.99) as usize];
            for s in [-1.0, 1.0] {
                let wide = a * (0.28 + 0.3 * r(5));
                let m = crate::works::sheet(24, 2, |p, q| v(at.x + s * (a - wide * p), at.y + h * q, z - 0.03 + 0.03 * (p * 24.0).sin()));
                w.add(m, of(F::Cloth, Vec3::from(c)));
            }
        }
        if r(6) > 0.8 {
            // something on the sill
            let x = at.x + (r(7) - 0.5) * a;
            let pot = lathe(&[p2(0.0, 0.0), p2(0.055, 0.0), p2(0.075, 0.13), p2(0.085, 0.13), p2(0.085, 0.16), p2(0.0, 0.15)], DVec3::ZERO, 18);
            w.add(moved(pot, DMat3::IDENTITY, v(x, at.y + 0.04, at.z - 0.24)), coat(F::Brick, 0.42, 0.17, 0.08));
        }
    }
}

/// Column standing on y = 0: base, slightly swelling shaft, leafy bell and square cap.
fn iron_post(h: f64, r: f64, fluted: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (foot, cap) = (r * 1.0, r * 2.3);
    join(&mut m, &soft_box(v(-r * 1.45, 0.0, -r * 1.45), v(r * 1.45, foot * 0.5, r * 1.45), 0.006));
    join(&mut m, &lathe(&[p2(r * 1.40, foot * 0.5), p2(r * 1.44, foot * 0.65), p2(r * 1.38, foot * 0.82), p2(r * 1.15, foot * 0.88), p2(r * 1.13, foot * 1.0), p2(r * 1.22, foot * 1.1), p2(r * 1.16, foot * 1.24), p2(r, foot * 1.3)], DVec3::ZERO, 28));
    let (y0, y1) = (foot * 1.3, h - cap);
    if fluted {
        let n = 16;
        let shaft = crate::works::sheet(n * 6, 6, |a, t| {
            let k = a * n as f64;
            let dip = (PI * k.fract()).sin() * r * 0.10;
            let big = r * (1.0 - 0.12 * t * t) - dip;
            v(-(a * TAU).cos() * big, y0 + (y1 - y0) * t, (a * TAU).sin() * big)
        });
        join(&mut m, &shaft);
    } else {
        join(&mut m, &lathe(&(0..=8).map(|i| { let t = f64::from(i) / 8.0; p2(r * (1.0 - 0.12 * t * t), y0 + (y1 - y0) * t) }).collect::<Vec<_>>(), DVec3::ZERO, 28));
    }
    // capital: neck ring, bell with two rows of leaves, abacus
    join(&mut m, &lathe(&[p2(r * 0.88, y1), p2(r * 1.02, y1 + r * 0.06), p2(r * 1.02, y1 + r * 0.14), p2(r * 0.86, y1 + r * 0.20), p2(r * 0.90, y1 + r * 1.0), p2(r * 1.10, y1 + r * 1.6), p2(r * 1.36, y1 + r * 1.95)], DVec3::ZERO, 28));
    for (row, n, y, tall) in [(0.0, 8, 0.2, 0.95), (0.5, 8, 0.75, 1.1)] {
        for i in 0..n {
            let a = (f64::from(i) + row) / f64::from(n) * TAU;
            let leaf = crate::works::sheet(4, 7, |p, q| {
                let half = r * 0.30 * (1.0 - (q * 1.25 - 0.35).abs().powi(2)).max(0.0) * (2.0 * p - 1.0);
                let out = r * (0.95 + 0.14 * q + 0.46 * q.powi(4));
                v(half, y1 + r * (y + tall * q - 0.35 * (q - 0.8).max(0.0) * 3.0), out - half.abs() * 0.25)
            });
            join(&mut m, &moved(leaf, DMat3::from_rotation_y(a), DVec3::ZERO));
        }
    }
    join(&mut m, &soft_box(v(-r * 1.55, h - r * 0.34, -r * 1.55), v(r * 1.55, h, r * 1.55), 0.008));
    m
}

/// Cornice along the front from x = `a` to `b`, its foot at `y`, with a row of small blocks.
fn cornice(w: &mut Works, a: f64, b: f64, y: f64, out: f64, high: f64, c: Coat) {
    // cast or pressed in lengths a man could lift
    let parts = ((b - a) / 2.4).ceil().max(1.0) as usize;
    let long = (b - a) / parts as f64;
    let length = w.shape(sweep(&cornice_profile(out, high), &[v(0.0, 0.0, 0.0), v(long, 0.0, 0.0)], DVec3::Y, false), c.finish);
    for i in 0..parts {
        w.stand(length, c, v(a + i as f64 * long, y, 0.0), 0.0);
    }
    let pitch = (high * 0.30).clamp(0.09, 0.22);
    let n = ((b - a) / pitch).floor() as usize;
    let gap = (b - a) / n as f64;
    for i in 0..n {
        let x = a + (i as f64 + 0.5) * gap;
        w.block(v(x - gap * 0.30, y + high * 0.51, out * 0.10), v(x + gap * 0.30, y + high * 0.635, out * 0.30), 0.004, c);
    }
}

/// The great cornice at the roof line on brackets; returns its top.
fn crown(w: &mut Works, s: &BuildingSpec, wide: f64, y: f64, marks: &[f64], out: f64, high: f64) -> f64 {
    let c = of(F::IronFront, s.trim);
    let parts = (wide / 2.4).ceil().max(1.0) as usize;
    for i in 0..parts {
        let x = |i: usize| wide * i as f64 / parts as f64;
        w.block(v(x(i), y - 0.02, -0.30), v(x(i + 1), y + high, 0.0), 0.001, c);
    }
    cornice(w, 0.0, wide, y, out, high, c);
    let b = w.shape(scroll_bracket(0.20, high * 0.66, out * 0.72), F::IronFront);
    for &x in marks {
        w.stand(b, c, v(x.clamp(0.12, wide - 0.12), y + high * 0.03, 0.02), 0.0);
    }
    // panels between them
    for p in marks.windows(2) {
        let (a, b) = (p[0] + 0.22, p[1] - 0.22);
        if b - a > 0.3 {
            w.add(moved(frame_ring(&[p2(a, 0.0), p2(b, 0.0), p2(b, high * 0.30), p2(a, high * 0.30)], 0.035, 0.0, 0.03, 0.01), DMat3::IDENTITY, v(0.0, y + high * 0.12, out * 0.065)), c);
        }
    }
    y + high
}

/// Gable over the middle of the cornice with the year in it.
fn gable(w: &mut Works, s: &BuildingSpec, x: f64, y: f64) {
    let c = of(F::IronFront, s.trim);
    let (a, h) = (1.55, 0.95);
    let round = luck(s.seed, 431) > 0.5;
    let mut o = vec![p2(-a, 0.0), p2(a, 0.0), p2(a, 0.22)];
    if round {
        o.extend((1..20).map(|i| { let t = PI * f64::from(i) / 20.0; p2(a * 0.98 * t.cos(), 0.22 + h * t.sin()) }));
    } else {
        o.push(p2(0.0, 0.22 + h));
    }
    o.push(p2(-a, 0.22));
    w.add(moved(plate(&o, -0.22, 0.10, 0.004), DMat3::IDENTITY, v(x, y, 0.05)), c);
    w.add(moved(frame_ring(&o, 0.10, 0.10, 0.22, 0.03), DMat3::IDENTITY, v(x, y, 0.05)), c);
    let year = format!("{}", 1866 + s.seed % 38);
    let tall = 0.30;
    w.add(moved(cut(&year, tall, 0.03), DMat3::IDENTITY, v(x, y + 0.32, 0.152)), of(F::IronFront, s.trim * 0.45));
    if !round {
        let ball = lathe(&[p2(0.0, 0.0), p2(0.09, 0.0), p2(0.06, 0.06), p2(0.05, 0.12), p2(0.13, 0.22), p2(0.15, 0.32), p2(0.10, 0.43), p2(0.03, 0.50), p2(0.0, 0.62)], DVec3::ZERO, 20);
        w.add(moved(ball, DMat3::IDENTITY, v(x, y + h + 0.18, 0.02)), c);
    }
}

fn spandrel(a: f64, rise: f64, over: f64) -> PieceMesh {
    let r = (a * a + rise * rise) / (2.0 * rise);
    let half = (a / r).asin();
    let mut o = vec![p2(a, rise + over), p2(-a, rise + over)];
    o.extend((0..=16).map(|i| { let t = half * (f64::from(i) / 8.0 - 1.0); p2(r * t.sin(), r * t.cos() - r + rise) }));
    plate(&o, -0.20, -0.02, 0.004)
}

/// Iron front above the shop.
fn iron_front(w: &mut Works, s: &BuildingSpec, wide: f64, main: bool) {
    let f = s.floors();
    let n = (wide / 2.35).round().max(1.0) as usize;
    let b = wide / n as f64;
    let c = of(F::IronFront, s.wall);
    let r = |k: u32| luck(s.seed, 460 + k);
    let (pier, arched, fluted, square) = (0.42, r(0) > 0.45, r(1) > 0.5, r(2) > 0.7);
    for k in 1..s.storeys {
        let (y0, y1) = (f[k], f[k + 1]);
        let (belt, foot) = (0.44, 0.42);
        let high = y1 - y0 - belt - foot;
        let a = (b - pier) * 0.5;
        let rise = if arched { (a * if r(3) > 0.5 { 0.95 } else { 0.35 }).min(high * 0.4) } else { 0.0 };
        let head = if arched { if rise > a * 0.9 { OpeningHead::Round } else { OpeningHead::Segmental { rise: rise / (2.0 * a) } } } else { OpeningHead::Flat };
        let win = Window::new(w, p2(a * 2.0, high), head, [1, 1], -0.14);
        let post = (!square).then(|| w.shape(iron_post(high + 0.02, 0.125, fluted), F::IronFront));
        let span = arched.then(|| w.shape(spandrel(a, rise, 0.0), F::IronFront));
        let key = w.shape(scroll_bracket(0.13, 0.34, 0.14), F::IronFront);
        for i in 0..=n {
            let x = i as f64 * b;
            let (x0, x1) = ((x - pier * 0.5).max(0.0), (x + pier * 0.5).min(wide));
            w.model.bears = true;
            w.block(v(x0, y0, -0.30), v(x1, y1 - belt, -0.02), 0.001, c);
            w.model.bears = false;
            w.block(v(x0 + 0.02, y0, -0.05), v(x1 - 0.02, y0 + foot - 0.03, 0.10), 0.010, c);
            let at = v(x.clamp(0.20, wide - 0.20), y0 + foot - 0.03, 0.0);
            if let Some(p) = post {
                w.stand(p, c, at, 0.0);
            } else {
                w.block(at + v(-0.15, 0.0, -0.05), at + v(0.15, high + 0.03, 0.05), 0.006, c);
                w.add(moved(frame_ring(&[p2(-0.10, 0.12), p2(0.10, 0.12), p2(0.10, high - 0.30), p2(-0.10, high - 0.30)], 0.022, 0.0, 0.022, 0.008), DMat3::IDENTITY, at + v(0.0, 0.0, 0.05)), c);
                w.block(at + v(-0.19, high - 0.16, -0.05), at + v(0.19, high + 0.03, 0.09), 0.012, c);
            }
            if i == n {
                continue;
            }
            let mid = x + b * 0.5;
            // panel under the window
            w.block(v(mid - a, y0, -0.28), v(mid + a, y0 + foot - 0.05, -0.05), 0.004, c);
            w.add(moved(frame_ring(&[p2(-a + 0.10, 0.09), p2(a - 0.10, 0.09), p2(a - 0.10, foot - 0.13), p2(-a + 0.10, foot - 0.13)], 0.03, 0.0, 0.028, 0.010), DMat3::IDENTITY, v(mid, y0, -0.05)), c);
            w.block(v(mid - a, y0 + foot - 0.06, -0.28), v(mid + a, y0 + foot, 0.06), 0.012, c);
            win.put(w, v(mid, y0 + foot, 0.0), s.sash, s.seed * 977 + (k * 40 + i) as u32);
            if let Some(q) = span {
                w.stand(q, c, v(mid, y0 + foot + high - rise, 0.0), 0.0);
                w.stand(key, c, v(mid, y0 + foot + high - 0.12, -0.03), 0.0);
            }
        }
        w.model.bears = true;
        for i in 0..n {
            w.block(v(i as f64 * b, y1 - belt, -0.30), v((i + 1) as f64 * b, y1, 0.0), 0.001, c);
        }
        w.model.bears = false;
        if k + 1 < s.storeys {
            cornice(w, 0.0, wide, y1 - belt, 0.30, belt + 0.04, c);
        }
    }
    let marks: Vec<f64> = (0..=n).map(|i| i as f64 * b).collect();
    let top = crown(w, s, wide, f[s.storeys] - 0.40, &marks, 0.85, 1.25);
    if main && wide > 9.0 {
        gable(w, s, wide * 0.5, top - 0.05);
    }
}

/// Three layers of brick and the joints between them.
const THICK: f64 = 3.0 * framing::LAYER;

/// Brick front above the shop, real bricks one by one.
fn brick_front(w: &mut Works, s: &BuildingSpec, wide: f64, main: bool, whole: bool) {
    let f = s.floors();
    let r = |k: u32| luck(s.seed, 480 + k);
    let loft = s.style == Style::Loft;
    let (pitch, size) = if loft { (2.35, p2(1.42, 2.35)) } else { (1.88, p2(0.98, 1.86)) };
    let n = (wide / pitch).round().max(1.0) as usize;
    let b = wide / n as f64;
    let head = if r(0) > 0.5 { OpeningHead::Segmental { rise: 0.13 } } else { OpeningHead::Flat };
    let panes = if loft { [2, 1] } else { [1, 1] };
    let win = Window::new(w, size, head, panes, -0.105);
    let top = f[s.storeys] + 0.10;
    let sill = |k: usize| f[k] + if loft { 0.72 } else { 0.68 };
    let mut holes = Vec::new();
    for k in 1..s.storeys {
        for i in 0..n {
            let mut h = opening_outline((i as f64 + 0.5) * b, sill(k), size.x, size.y, head, 12);
            h.dedup_by(|a, b| a.distance(*b) < 1e-6);
            holes.push(h);
        }
    }
    let cover = WallCoverSpec {
        cover: WallCover::Brick { bond: if r(1) > 0.5 { BrickBond::Flemish } else { BrickBond::Running }, length: 0.203, height: 0.057, depth: 0.098, joint: 0.010, recess: 0.005 },
        ..WallCoverSpec::brick(BrickBond::Running)
    };
    let frame = WallFrame { origin: DVec2::ZERO, along: DVec2::X, inward: DVec2::Y };
    let outline = [p2(0.0, f[1]), p2(wide, f[1]), p2(wide, top), p2(0.0, top)];
    // a street front of the 1890s, laid by hand
    let hand = Hand::new(1.0, u64::from(s.seed));
    if let Ok(mut wall) = brickwork::lay(&frame, &outline, &holes, &cover, &hand, 0.09, u64::from(s.seed)) {
        if whole {
            wall.bricks.backing = PieceMesh::default();
        }
        w.laid(wall.bricks, |_, _| of(F::Brick, s.wall), of(F::Mortar, s.wall * 0.4 + Vec3::new(0.16, 0.15, 0.13)));
    }
    if whole {
        let open: Vec<(DVec2, DVec2)> = holes.iter().map(|h| h.iter().fold((DVec2::MAX, DVec2::MIN), |a, q| (a.0.min(*q), a.1.max(*q)))).collect();
        let inner = framing::panels(p2(THICK, f[1]), p2(wide - THICK, top), &open, THICK - 0.100, of(F::Brickwork, common_brick(s.seed)));
        w.append(&inner, v(0.0, 0.0, -0.100), 0.0);
    } else {
        w.add(pierced(&outline, &holes, -0.34, -0.12), coat(F::Plaster, 0.55, 0.53, 0.47));
    }
    let trim = of(if loft { F::Bluestone } else { F::IronFront }, s.trim);
    let slab = w.shape(window_sill(size.x + 0.22, 0.11, 0.07, 0.12), trim.finish);
    let hood = {
        let mut m = PieceMesh::default();
        let a = size.x * 0.5 + 0.10;
        join(&mut m, &soft_box(v(-a, 0.0, -0.05), v(a, 0.20, 0.055), 0.006));
        join(&mut m, &sweep(&cornice_profile(0.20, 0.17), &[v(-a - 0.04, 0.19, 0.0), v(a + 0.04, 0.19, 0.0)], DVec3::Y, false));
        for x in [-1.0, 1.0] {
            join(&mut m, &moved(scroll_bracket(0.10, 0.34, 0.13), DMat3::IDENTITY, v(x * (a - 0.05), -0.13, 0.0)));
        }
        w.shape(m, trim.finish)
    };
    let lintel = w.shape(soft_box(v(-size.x * 0.5 - 0.14, 0.0, -0.09), v(size.x * 0.5 + 0.14, 0.27, 0.018), 0.008), trim.finish);
    for k in 1..s.storeys {
        for i in 0..n {
            let at = v((i as f64 + 0.5) * b, sill(k), 0.0);
            win.put(w, at, s.sash, s.seed * 613 + (k * 40 + i) as u32);
            w.stand(slab, trim, at - v(0.0, 0.11, 0.0), 0.0);
            if head == OpeningHead::Flat || !loft {
                w.stand(if loft { lintel } else { hood }, trim, at + v(0.0, size.y - if head == OpeningHead::Flat { 0.0 } else { 0.04 }, 0.0), 0.0);
            }
        }
        // a stone band now and then, and star washers where the floor beams are tied to the wall
        if loft && (k == 1 || r(3) > 0.6) {
            w.add(sweep(&[p2(-0.05, 0.0), p2(0.045, 0.0), p2(0.06, 0.02), p2(0.06, 0.12), p2(0.0, 0.17), p2(-0.05, 0.17)], &[v(0.0, f[k] + 0.12, 0.0), v(wide, f[k] + 0.12, 0.0)], DVec3::Y, false), trim);
        } else if loft {
            let star: Vec<DVec2> = (0..10).map(|i| DVec2::from_angle(f64::from(i) / 10.0 * TAU + FRAC_PI_2) * if i % 2 == 0 { 0.13 } else { 0.055 }).collect();
            let star = w.shape(plate(&star, 0.0, 0.028, 0.004), F::IronFront);
            for i in 0..=n {
                w.stand(star, coat(F::IronFront, 0.03, 0.03, 0.03), v((i as f64 * b).clamp(0.3, wide - 0.3), f[k] - 0.12, 0.002), 0.0);
            }
        }
    }
    let marks: Vec<f64> = (0..=(wide / 1.05).round() as usize).map(|i| i as f64 * wide / (wide / 1.05).round()).collect();
    let of_iron = BuildingSpec { trim: if loft { s.trim } else { s.trim * 0.8 }, ..s.clone() };
    crown(w, &of_iron, wide, top - 0.05, &marks, 0.62, 0.95);
    if main && (!loft || r(5) > 0.45) {
        let across = 2.0 * b - (b - size.x) + 0.30;
        let x = if n >= 4 { b * ((n / 2 - 1) as f64 + 1.0) } else { wide * 0.5 };
        fire_escape(w, s, x, across.min(wide - 0.4), &(1..s.storeys).map(|k| sill(k) - 0.22).collect::<Vec<_>>());
    }
}

/// Iron balconies and ladders down the front, `across` wide around `x`.
fn fire_escape(w: &mut Works, s: &BuildingSpec, x: f64, across: f64, levels: &[f64]) {
    let c = of(F::OldPaint, [Vec3::new(0.022, 0.022, 0.022), Vec3::new(0.03, 0.065, 0.05), Vec3::new(0.16, 0.05, 0.03)][s.seed as usize % 3]);
    let (a, deep, rail) = (across * 0.5, 0.98, 0.92);
    let flat = Rolled::Angle(0.045, 0.006);
    // the ladder's hole is at one end, by turns
    let deck = |hole: f64| {
        let mut m = PieceMesh::default();
        let n = (deep / 0.062) as usize;
        for i in 0..n {
            let z = 0.08 + (deep - 0.10) * i as f64 / (n - 1) as f64;
            let (mut x0, mut x1) = (-a, a);
            if z > 0.42 {
                if hole > 0.0 { x1 = a - 1.35 } else { x0 = -a + 1.35 }
            }
            join(&mut m, &soft_box(v(x0, -0.016, z - 0.016), v(x1, 0.0, z + 0.016), 0.002));
        }
        let posts = (across / 0.95).round() as usize;
        for i in 0..=posts {
            let x = -a + across * i as f64 / posts as f64;
            join(&mut m, &bar(flat, v(x, -0.02, 0.0), v(x, -0.02, deep), DVec3::Y));
            // brackets under the ends
            if i == 0 || i == posts || i == posts / 2 {
                join(&mut m, &tube(&[v(x, -0.62, 0.0), v(x, -0.50, 0.05), v(x, -0.05, deep * 0.86)], 0.014, 8));
            }
        }
        let rim = [v(-a, 0.0, 0.0), v(-a, 0.0, deep), v(a, 0.0, deep), v(a, 0.0, 0.0)];
        for y in [0.02, rail * 0.52, rail] {
            for e in rim.windows(2) {
                let t = if y > rail * 0.9 { 0.020 } else { 0.012 };
                let d = (e[1] - e[0]).normalize();
                let turn = DMat3::from_cols(d, DVec3::Y, d.cross(DVec3::Y));
                let l = e[0].distance(e[1]);
                join(&mut m, &moved(soft_box(v(-0.01, -t, -0.005), v(l + 0.01, t, 0.005), 0.001), turn, e[0] + DVec3::Y * y));
            }
        }
        for e in rim.windows(2) {
            let l = e[0].distance(e[1]);
            let n = (l / 0.115).round() as usize;
            for i in 0..=n {
                let p = e[0].lerp(e[1], i as f64 / n as f64);
                let t = if i % 8 == 0 { 0.011 } else { 0.0055 };
                join(&mut m, &soft_box(p + v(-t, 0.0, -t), p + v(t, rail, t), 0.001));
            }
        }
        m
    };
    let decks = [deck(1.0), deck(-1.0)].map(|m| w.shape(m, F::OldPaint));
    for (i, &y) in levels.iter().enumerate() {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        w.stand(decks[i % 2], c, v(x, y, 0.0), 0.0);
        let mut m = PieceMesh::default();
        let (foot, head) = if i == 0 {
            // the last ladder hangs clear of the pavement
            (v(side * (a - 0.55), y - 0.25, 0.70), v(side * (a - 0.55), y + 0.95, 0.70))
        } else {
            (v(side * (a - 1.20) - side * (levels[i] - levels[i - 1]) * 0.52, levels[i - 1] - y, 0.70), v(side * (a - 0.55) - side * 0.35, 0.95, 0.70))
        };
        if i == 0 {
            for z in [-0.20, 0.20] {
                join(&mut m, &soft_box(v(foot.x + z - 0.006, -1.9, 0.66), v(foot.x + z + 0.006, 1.0, 0.71), 0.002));
            }
            for k in 0..10 {
                let y = -1.8 + f64::from(k) * 0.29;
                join(&mut m, &tube(&[v(foot.x - 0.20, y, 0.685), v(foot.x + 0.20, y, 0.685)], 0.010, 8));
            }
        } else {
            let top = v(head.x, 0.0, 0.70);
            for z in [-0.25, 0.25] {
                let d = DVec3::Z * z;
                let (p, q) = (foot + d, top + d);
                let dir = (q - p).normalize();
                let turn = DMat3::from_cols(dir, DVec3::Z.cross(dir), DVec3::Z);
                join(&mut m, &moved(soft_box(v(0.0, -0.05, -0.005), v(p.distance(q), 0.05, 0.005), 0.001), turn, p));
                join(&mut m, &tube(&[p + DVec3::Y * 0.10, p + DVec3::Y * 0.85, q + DVec3::Y * 0.85, q + DVec3::Y * 0.02], 0.011, 8));
            }
            let steps = ((top.y - foot.y) / 0.24).round() as usize;
            for k in 1..steps {
                let p = foot.lerp(top, k as f64 / steps as f64);
                join(&mut m, &soft_box(p + v(-0.085, -0.008, -0.25), p + v(0.085, 0.004, 0.25), 0.002));
            }
        }
        w.add(moved(m, DMat3::IDENTITY, v(x, y, 0.0)), c);
    }
}

/// Shop front between the pavement and the first floor.
fn shop(w: &mut Works, s: &BuildingSpec, wide: f64, high: f64, main: bool, whole: bool) {
    let r = |k: u32| luck(s.seed, 500 + k);
    let paint = if s.style == Style::Iron { s.wall } else { [Vec3::new(0.035, 0.10, 0.075), Vec3::new(0.13, 0.03, 0.025), Vec3::new(0.02, 0.05, 0.11), Vec3::new(0.03, 0.03, 0.03), Vec3::new(0.40, 0.34, 0.22)][(r(0) * 4.99) as usize] };
    let c = of(F::IronFront, paint);
    let n = (wide / 2.75).round().max(2.0) as usize;
    let b = wide / n as f64;
    let door = n / 2;
    let beam = 0.95;
    let clear = high - beam;
    let post = w.shape(iron_post(clear, 0.115, true), F::IronFront);
    let glass = coat(F::Glass, 0.97, 0.98, 0.97);
    // granite step along the whole front
    w.model.bears = true;
    for i in 0..n {
        let x = i as f64 * b;
        w.block(v(x + 0.001, -0.17, -0.40), v(x + b - 0.001, 0.13, 0.10), 0.006, coat(F::Granite, 0.42, 0.41, 0.40));
        for k in 0..3 {
            let y = -1.6 + 0.476 * f64::from(k);
            w.block(v(x + 0.002, y, -0.40), v(x + b - 0.002, y + 0.474, 0.08), 0.006, coat(F::Granite, 0.30, 0.29, 0.28));
        }
    }
    for i in 0..=n {
        let x = i as f64 * b;
        w.model.bears = true;
        w.stand(post, c, v(x.clamp(0.19, wide - 0.19), 0.13, -0.06), 0.0);
        w.block(v((x - 0.13).max(0.0), 0.13, -0.42), v((x + 0.13).min(wide), clear + 0.13, -0.20), 0.004, c);
        w.model.bears = false;
        if i == n {
            continue;
        }
        let (x0, x1) = (x + 0.13, x + b - 0.13);
        let bar_y = 0.13 + clear * 0.74;
        // transom lights, on every bay
        let ring = |lo: DVec2, hi: DVec2, t: f64| frame_ring(&[lo, p2(hi.x, lo.y), hi, p2(lo.x, hi.y)], t, -0.06, 0.0, 0.012);
        let top = 0.13 + clear;
        let set = v(0.0, 0.0, -0.24);
        w.add(moved(ring(p2(x0, bar_y), p2(x1, top), 0.055), DMat3::IDENTITY, set), c);
        for k in 1..4 {
            let q = x0 + (x1 - x0) * f64::from(k) / 4.0;
            w.block(v(q - 0.014, bar_y, -0.29), v(q + 0.014, top, -0.25), 0.004, c);
        }
        w.block(v(x0 + 0.04, bar_y + 0.04, -0.274), v(x1 - 0.04, top - 0.04, -0.268), 0.0, glass);
        if i == door || (!main && i != 0 && r(20 + i as u32) > 0.7) {
            // a pair of glazed doors, set back
            let set = v(0.0, 0.0, -1.0);
            w.block(v(x0, 0.0, -1.2), v(x1, 0.135, -0.2), 0.004, coat(F::Granite, 0.36, 0.35, 0.34));
            for (x, s) in [(x0, 0.0), (x1 - 0.05, 0.0)] {
                w.block(v(x + s, 0.13, -1.02), v(x + 0.05, 0.62, -0.24), 0.004, c);
                w.block(v(x + 0.02, 0.62, -1.0), v(x + 0.028, bar_y, -0.26), 0.0, glass);
            }
            w.block(v(x0, bar_y - 0.05, -1.06), v(x1, bar_y + 0.05, -0.24), 0.004, c);
            let mid = (x0 + x1) * 0.5;
            for (a, b) in [(x0 + 0.05, mid - 0.004), (mid + 0.004, x1 - 0.05)] {
                w.add(moved(ring(p2(a, 0.15), p2(b, bar_y - 0.05), 0.095), DMat3::IDENTITY, set), of(F::Wood, Vec3::new(0.22, 0.10, 0.04)));
                w.block(v(a + 0.08, 0.20, -1.05), v(b - 0.08, 0.70, -1.02), 0.006, of(F::Wood, Vec3::new(0.22, 0.10, 0.04)));
                w.block(v(a + 0.08, 0.70, -1.036), v(b - 0.08, bar_y - 0.13, -1.028), 0.0, glass);
                let hx = if a < mid - 0.1 { b - 0.05 } else { a + 0.05 };
                w.add(tube(&[v(hx, 0.95, -0.995), v(hx, 0.95, -0.94), v(hx, 1.30, -0.94), v(hx, 1.30, -0.995)], 0.011, 10), coat(F::Polished, 0.72, 0.52, 0.24));
            }
            continue;
        }
        // stall riser with panels, a sill, and one great pane
        w.block(v(x0, 0.13, -0.36), v(x1, 0.62, -0.23), 0.004, c);
        w.add(moved(ring(p2(x0 + 0.10, 0.22), p2(x1 - 0.10, 0.54), 0.03), DMat3::IDENTITY, v(0.0, 0.0, -0.21)), c);
        w.block(v(x0, 0.61, -0.40), v(x1, 0.67, -0.17), 0.010, c);
        w.add(moved(ring(p2(x0, 0.66), p2(x1, bar_y), 0.045), DMat3::IDENTITY, set), c);
        w.block(v(x0 + 0.03, 0.69, -0.274), v(x1 - 0.03, bar_y - 0.03, -0.266), 0.0, glass);
        // behind the glass: a wooden floor, and what the shop sells
        w.block(v(x0, 0.17, -1.15), v(x1, 0.67, -0.42), 0.006, coat(F::Wood, 0.36, 0.22, 0.11));
        goods::window(w, s.shop.1, x0, x1, 0.67, s.seed * 31 + i as u32);
    }
    // the sign board and its cornice
    let y = 0.13 + clear;
    w.model.bears = true;
    for i in 0..n {
        w.block(v(i as f64 * b, y, -0.42), v((i + 1) as f64 * b, high, 0.0), 0.001, c);
    }
    w.model.bears = false;
    cornice(w, 0.0, wide, high - 0.42, 0.34, 0.44, of(F::IronFront, if s.style == Style::Iron { paint } else { s.trim }));
    if main {
        let tall = 0.27f64.min(wide * 0.62 / width(s.shop.0, 1.0));
        let half = width(s.shop.0, tall) * 0.5 + 0.35;
        let board = [Vec3::new(0.015, 0.05, 0.04), Vec3::new(0.09, 0.012, 0.012), Vec3::new(0.012, 0.022, 0.06), Vec3::new(0.02, 0.02, 0.02)][(r(1) * 3.99) as usize];
        let (lo, hi) = (y + 0.03, y + 0.45);
        w.block(v(wide * 0.5 - half, lo, 0.0), v(wide * 0.5 + half, hi, 0.035), 0.006, of(F::Enamel, board));
        w.add(moved(cut(s.shop.0, tall, 0.010), DMat3::IDENTITY, v(wide * 0.5, (lo + hi - tall) * 0.5, 0.036)), coat(F::Enamel, 0.78, 0.60, 0.26));
        if r(2) > 0.45 {
            awning(w, s, b * 0.1, wide - b * 0.1, y - 0.02);
        }
    }
    if main {
        interior(w, s, wide, high, whole);
    }
}

/// Striped canvas on an iron frame over the shop windows.
fn awning(w: &mut Works, s: &BuildingSpec, a: f64, b: f64, y: f64) {
    let two = [Vec3::new(0.74, 0.70, 0.60), [Vec3::new(0.04, 0.17, 0.10), Vec3::new(0.40, 0.04, 0.03), Vec3::new(0.05, 0.09, 0.24)][s.seed as usize % 3]];
    let n = ((b - a) / 0.26).round() as usize;
    let gap = (b - a) / n as f64;
    let (out, drop) = (1.45, 0.72);
    for i in 0..n {
        let x = a + i as f64 * gap;
        let m = crate::works::sheet(3, 14, |p, q| {
            let (z, h) = if q < 0.86 { let t = q / 0.86; (0.03 + out * t, y - drop * t - 0.05 * (PI * t).sin()) } else { let t = (q - 0.86) / 0.14; (0.03 + out + 0.02 * t, y - drop - 0.22 * t * (0.82 + 0.18 * (PI * p).sin())) };
            v(x + gap * p, h - 0.012 * (((x + gap * p) - a) / (b - a) * PI * 4.0).sin().abs(), z)
        });
        w.add(m, of(F::Cloth, two[i % 2]));
    }
    let iron = coat(F::Rust, 0.10, 0.09, 0.08);
    for x in [a + 0.02, (a + b) * 0.5, b - 0.02] {
        w.add(tube(&[v(x, y - drop - 0.01, 0.02), v(x, y - drop - 0.02, out)], 0.012, 8), iron);
        w.add(tube(&[v(x, y - 0.02, 0.03), v(x, y - drop - 0.02, out)], 0.010, 8), iron);
    }
    w.add(tube(&[v(a, y - drop - 0.02, out + 0.01), v(b, y - drop - 0.02, out + 0.01)], 0.014, 8), iron);
}

/// The room behind a shop front: floor, shelves, a counter and lamps.
fn interior(w: &mut Works, s: &BuildingSpec, wide: f64, high: f64, whole: bool) {
    let (back, y) = (s.shop_back(), 0.14);
    let r = |k: u32| luck(s.seed, 540 + k);
    let boards = coat(F::Wood, 0.34, 0.20, 0.10);
    let n = (wide / 0.14) as usize;
    let gap = (wide - 0.6) / n as f64;
    let board = w.shape(soft_box(v(0.0008, -0.03, back), v(gap - 0.0008, 0.0, -0.42), 0.002), F::Wood);
    for i in 0..n {
        w.model.bears = true;
        w.stand(board, boards, v(0.3 + i as f64 * gap, y - 0.002 * luck(i as u32, s.seed), 0.0), 0.0);
    }
    w.model.bears = false;
    let paint = [[0.55, 0.52, 0.42], [0.30, 0.38, 0.34], [0.62, 0.60, 0.55]][(r(0) * 2.99) as usize];
    if !whole {
        w.block(v(0.3, -0.2, back - 0.15), v(wide - 0.3, high, back), 0.004, of(F::Plaster, Vec3::from(paint)));
    }
    goods::room(w, s.shop.1, wide, back, y, s.seed);
    let glow = Vec3::new(3.0, 2.15, 1.25);
    for i in 0..((wide / 1.9) as usize).max(2) {
        for z in [-1.7, back * 0.68] {
            let at = v(0.95 + (wide - 1.9) * i as f64 / ((wide / 1.9) as usize).max(2).saturating_sub(1).max(1) as f64, high - 1.35, z);
            let shade = lathe(&[p2(0.03, 0.16), p2(0.05, 0.12), p2(0.19, 0.0), p2(0.195, -0.005), p2(0.045, 0.118), p2(0.0, 0.12)], DVec3::ZERO, 28);
            w.add(moved(shade, DMat3::IDENTITY, at), coat(F::Enamel, 0.03, 0.10, 0.07));
            w.add(tube(&[at + v(0.0, 0.15, 0.0), v(at.x, high - 0.35, at.z)], 0.006, 6), coat(F::Rubber, 0.03, 0.03, 0.03));
            w.lamp(at + v(0.0, 0.005, 0.0), v(0.10, 0.0, 0.0), v(0.0, 0.0, 0.10), glow * 9.0);
        }
    }
}

/// Floors, partitions and a few lit lamps, so that windows look into rooms.
fn rooms(w: &mut Works, s: &BuildingSpec, whole: bool) {
    let f = s.floors();
    let (x0, x1, z1) = (0.31, s.width - 0.31, -s.depth + 0.31);
    for k in 1..=s.storeys {
        if !whole {
            w.block(v(x0, f[k] - 0.34, z1), v(x1, f[k] - 0.02, -0.345), 0.004, if k == s.storeys { coat(F::Plaster, 0.6, 0.58, 0.52) } else { coat(F::Wood, 0.30, 0.18, 0.09) });
            w.block(v(x0, f[k] - 0.36, z1), v(x1, f[k] - 0.341, -0.345), 0.001, coat(F::Plaster, 0.68, 0.66, 0.60));
        }
        if k == s.storeys {
            break;
        }
        let r = |q| luck(s.seed * 7 + k as u32, 560 + q);
        let c = [[0.62, 0.58, 0.47], [0.36, 0.44, 0.42], [0.60, 0.42, 0.30], [0.70, 0.69, 0.65], [0.40, 0.20, 0.16]][(r(0) * 4.99) as usize];
        let paint = of(F::Plaster, Vec3::from(c));
        let z = -(3.6 + 1.6 * r(1)).min(s.depth * 0.4);
        if !whole {
            w.block(v(x0, f[k], z - 0.12), v(x1, f[k + 1] - 0.36, z), 0.002, paint);
        }
        let parts = (s.width / 4.2).round().max(1.0) as u32;
        for i in (1..parts).filter(|_| !whole) {
            let x = s.width * f64::from(i) / f64::from(parts);
            w.block(v(x - 0.06, f[k], z), v(x + 0.06, f[k + 1] - 0.36, -0.36), 0.002, paint);
        }
        for i in 0..parts {
            let x = s.width * (f64::from(i) + 0.5) / f64::from(parts);
            // furniture seen from the street: tops of cupboards, pictures
            w.block(v(x - 0.6, f[k], z + 0.02), v(x + 0.5, f[k] + 1.9 + 0.3 * r(6 + i), z + 0.5), 0.006, coat(F::Wood, 0.20, 0.10, 0.05));
            w.block(v(x + 0.75, f[k] + 1.3, z), v(x + 1.35, f[k] + 2.1, z + 0.03), 0.004, coat(F::Print, 0.25 + 0.4 * r(7 + i) as f32, 0.30, 0.28));
            if r(10 + i) > 0.55 {
                let at = v(x, f[k + 1] - 0.95, z * 0.5);
                w.block(at + v(-0.006, 0.09, -0.006), at + v(0.006, 0.60, 0.006), 0.001, coat(F::Polished, 0.45, 0.32, 0.12));
                w.add(moved(lathe(&[p2(0.0, 0.10), p2(0.09, 0.09), p2(0.15, 0.0), p2(0.09, -0.09), p2(0.0, -0.10)], DVec3::ZERO, 20), DMat3::IDENTITY, at), coat(F::Lamp, 5.0, 3.6, 2.1));
                w.lamps.push(crate::works::Lamp { center: at - DVec3::Y * 0.11, half_u: v(0.14, 0.0, 0.0), half_v: v(0.0, 0.0, 0.14), light: Vec3::new(16.0, 11.5, 6.7) });
            }
        }
    }
}

/// Wooden tank on steel legs, as on most roofs taller than the street's water pressure.
#[must_use]
pub fn water_tank(seed: u32) -> Works {
    let mut w = Works::default();
    let steel = coat(F::Rust, 0.085, 0.055, 0.04);
    let (legs, r, h) = (2.6 + 1.2 * luck(seed, 1), 1.62, 3.1);
    let l = Rolled::Joist(0.14, 0.14, 0.01);
    for (x, z) in [(-1.1, -1.1), (1.1, -1.1), (1.1, 1.1), (-1.1, 1.1)] {
        w.add(bar(l, v(x * 1.12, 0.0, z * 1.12), v(x, legs, z), DVec3::Z), steel);
        w.block(v(x * 1.12 - 0.2, -0.05, z * 1.12 - 0.2), v(x * 1.12 + 0.2, 0.03, z * 1.12 + 0.2), 0.004, coat(F::Concrete, 0.3, 0.3, 0.28));
        let (nx, nz) = (-z, x);
        w.add(tube(&[v(x * 1.1, 0.3, z * 1.1), v(nx, legs - 0.2, nz)], 0.013, 8), steel);
        w.add(tube(&[v(nx * 1.1, 0.3, nz * 1.1), v(x, legs - 0.2, z)], 0.013, 8), steel);
        w.add(bar(l, v(x, legs, z), v(nx, legs, nz), DVec3::Y), steel);
    }
    for i in 0..8 {
        let z = -1.5 + 3.0 * f64::from(i) / 7.0;
        w.block(v(-1.6, legs + 0.07, z - 0.05), v(1.6, legs + 0.26, z + 0.05), 0.006, coat(F::Creosote, 0.16, 0.12, 0.085));
    }
    let y = legs + 0.27;
    let n = 56;
    let wide = TAU * r / f64::from(n);
    let stave = w.shape(soft_box(v(-wide * 0.5 + 0.001, 0.0, -0.05), v(wide * 0.5 - 0.001, h, 0.0), 0.005), F::Creosote);
    for i in 0..n {
        let a = f64::from(i) / f64::from(n) * TAU;
        let q = luck(i as u32, seed) as f32 * 0.10;
        w.stand(stave, coat(F::Creosote, 0.21 + q, 0.155 + q * 0.8, 0.105 + q * 0.6), v(a.sin() * r, y - 0.02 * luck(i as u32, 9), a.cos() * r), a);
    }
    w.add(lathe(&[p2(0.0, y + 0.02), p2(r - 0.05, y + 0.02), p2(r - 0.05, y + h - 0.1), p2(r - 0.07, y + h - 0.1), p2(r - 0.07, y + 0.07), p2(0.0, y + 0.07)], DVec3::ZERO, 32), coat(F::Creosote, 0.08, 0.06, 0.045));
    // hoops closer together where the water presses hardest
    let mut q = 0.12;
    while q < h - 0.15 {
        let ring: Vec<DVec3> = (0..=48).map(|i| { let a = f64::from(i) / 48.0 * TAU; v(a.sin() * (r + 0.008), y + q, a.cos() * (r + 0.008)) }).collect();
        w.add(tube(&ring, 0.010, 6), steel);
        q += 0.16 + 0.11 * q;
    }
    w.add(lathe(&[p2(0.0, y + h + 0.97), p2(0.10, y + h + 0.93), p2(r + 0.16, y + h - 0.03), p2(r + 0.17, y + h + 0.01), p2(0.10, y + h + 0.98), p2(0.0, y + h + 1.02)], DVec3::ZERO, 12), coat(F::Asphalt, 0.10, 0.095, 0.09));
    w.add(tube(&[v(0.2, y, 0.1), v(0.2, 0.0, 0.1)], 0.07, 12), steel);
    // ladder
    for x in [-0.2, 0.2] {
        w.add(tube(&[v(x, 0.0, r + 0.14), v(x, y + h, r + 0.14)], 0.014, 8), steel);
    }
    for i in 0..((y + h) / 0.3) as usize {
        let q = 0.2 + i as f64 * 0.3;
        w.add(tube(&[v(-0.2, q, r + 0.14), v(0.2, q, r + 0.14)], 0.009, 6), steel);
    }
    w
}

/// The inside of a whole house: floors on their joists, partitions of lath and plaster, stairs.
fn timbers(w: &mut Works, s: &BuildingSpec) {
    let f = s.floors();
    let (x0, x1, z0, z1) = (THICK, s.width - THICK, -s.depth + THICK, -0.43);
    let shaft = s.stairs();
    let oak = coat(F::Wood, 0.34, 0.20, 0.10);
    framing::floor(w, [x0, x1, z0, s.shop_back()], 0.14, None, oak, -0.4, s.seed);
    // the shop has its own boards
    framing::floor(w, [x0, x1, s.shop_back(), z1], 0.108, None, oak, -0.4, s.seed + 50);
    let shop = [[0.55, 0.52, 0.42], [0.30, 0.38, 0.34], [0.62, 0.60, 0.55]][(luck(s.seed, 540) * 2.99) as usize];
    framing::partition(w, p2(x0, s.shop_back() - 0.08), p2(x1, s.shop_back() - 0.08), 0.14, f[1] - 0.14 - 0.33, Some(s.width * 0.6), of(F::Plaster, Vec3::from(shop)));
    for k in 1..=s.storeys {
        let below = if k == 1 { 0.14 } else { f[k - 1] };
        framing::floor(w, [x0, x1, z0, if k == 1 { z1 } else { -THICK - 0.02 }], f[k] - if k == s.storeys { 0.02 } else { 0.0 }, Some(shaft), oak, below, s.seed + k as u32);
        framing::stairs(w, shaft, below, f[k], s.seed + k as u32);
        let r = |q: u32| luck(s.seed * 7 + k as u32, 560 + q);
        let high = if k == s.storeys { continue } else { f[k + 1] - f[k] - 0.33 };
        let c = [[0.62, 0.58, 0.47], [0.36, 0.44, 0.42], [0.60, 0.42, 0.30], [0.70, 0.69, 0.65], [0.40, 0.20, 0.16]][(r(0) * 4.99) as usize];
        let paint = of(F::Plaster, Vec3::from(c));
        let z = -(3.6 + 1.6 * r(1)).min(s.depth * 0.4);
        framing::partition(w, p2(x0, z - 0.06), p2(x1, z - 0.06), f[k], high, Some(s.width * 0.55), paint);
        let parts = (s.width / 4.2).round().max(1.0) as u32;
        for i in 1..parts {
            let x = s.width * f64::from(i) / f64::from(parts);
            framing::partition(w, p2(x, -THICK - 0.03), p2(x, z), f[k], high, Some(0.5), paint);
        }
        // round the stairs, and rooms at the back
        framing::partition(w, p2(shaft[1] + 0.09, shaft[3]), p2(shaft[1] + 0.09, shaft[2]), f[k], high, Some(0.4), paint);
        let back = shaft[2] - 0.09;
        if back - z0 > 2.5 {
            framing::partition(w, p2(x0, back), p2(x1, back), f[k], high, Some(s.width * 0.5), paint);
        }
    }
}

fn roof(w: &mut Works, s: &BuildingSpec, whole: bool) {
    let y = s.height();
    let r = |k: u32| luck(s.seed, 580 + k);
    let brick = of(F::Brickwork, if s.style == Style::Iron { common_brick(s.seed) } else { s.wall });
    let (wd, d) = (s.width, s.depth);
    let shaft = s.stairs();
    let (hx, hz) = (shaft[0].midpoint(shaft[1]) + 0.05, shaft[2].midpoint(shaft[3]));
    let tar = coat(F::Asphalt, 0.13, 0.125, 0.12);
    if whole {
        // cinders under sheets of tarred felt, a metre wide, with the hole for the stairs left open
        let n = (d - 0.62) as usize;
        let (long, across) = ((d - 0.62) / n as f64, (wd - 2.0 * THICK) / 6.0);
        for i in 0..n {
            let (z0, z1) = (-0.31 - (i + 1) as f64 * long, -0.31 - i as f64 * long);
            let hit = z0 < shaft[3] && z1 > shaft[2];
            let from = if hit { shaft[1] } else { THICK };
            for k in 0..6 {
                let (a, b) = ((THICK + f64::from(k) * across).max(from), THICK + f64::from(k + 1) * across);
                if b - a > 0.02 {
                    w.model.bears = true;
                    w.block(v(a, y - 0.02, z0), v(b, y + 0.085, z1), 0.001, coat(F::Concrete, 0.16, 0.15, 0.14));
                }
            }
            w.model.bears = false;
            w.block(v(from, y + 0.085, z0 - 0.03), v(wd - THICK, y + 0.10, z1), 0.001, tar);
        }
    } else {
        w.block(v(0.3, y - 0.02, -d + 0.3), v(wd - 0.3, y + 0.10, -0.3), 0.004, tar);
    }
    // tarred seams
    for i in 1..(d / 1.0) as usize {
        w.block(v(0.32, y + 0.099, -(i as f64) - 0.04), v(wd - 0.32, y + 0.108, -(i as f64) + 0.04), 0.003, coat(F::Asphalt, 0.045, 0.045, 0.048));
    }
    let up = 0.95;
    let cope = coat(F::Bluestone, 0.40, 0.24, 0.16);
    for (a, b) in [(v(0.0, y, -d), v(0.3, y + up, -0.3)), (v(wd - 0.3, y, -d), v(wd, y + up, -0.3)), (v(0.3, y, -d), v(wd - 0.3, y + up, -d + 0.3))] {
        if !whole {
            w.block(a, b, 0.004, brick);
        }
        let long = if b.x - a.x > 0.4 { b.x - a.x } else { b.z - a.z };
        let n = (long / 0.62).round();
        for i in 0..n as usize {
            let (t0, t1) = (i as f64 / n, (i + 1) as f64 / n);
            let (p, q) = if b.x - a.x > 0.4 { (v(a.x + long * t0 + 0.003, b.y, a.z - 0.04), v(a.x + long * t1 - 0.003, b.y + 0.07, b.z + 0.04)) } else { (v(a.x - 0.04, b.y, a.z + long * t0 + 0.003), v(b.x + 0.04, b.y + 0.07, a.z + long * t1 - 0.003)) };
            w.block(p, q, 0.022, cope);
        }
    }
    // stair house
    let single = of(F::Brick, brick.color);
    let deep = (shaft[3] - shaft[2]) * 0.5 + 0.14;
    if whole {
        for (a, b) in [(p2(hx - 1.3, hz + deep), p2(hx + 1.3, hz + deep)), (p2(hx + 1.3, hz + deep - 0.1), p2(hx + 1.3, hz - deep + 0.1)), (p2(hx + 1.3, hz - deep), p2(hx - 1.3, hz - deep)), (p2(hx - 1.3, hz - deep + 0.1), p2(hx - 1.3, hz + deep - 0.1))] {
            framing::plain_wall(w, a, b, y - 0.02, 2.47, 0.1, brick);
        }
        w.model.bears = true;
        for i in 0..=8 {
            let z = hz + (deep - 0.1) * (f64::from(i) / 4.0 - 1.0);
            w.block(v(hx - 1.25, y + 2.45, z - 0.03), v(hx + 1.25, y + 2.60, z + 0.03), 0.002, coat(F::Wood, 0.33, 0.21, 0.11));
        }
        for i in 0..19 {
            let x = hx - 1.42 + 0.1495 * f64::from(i);
            w.block(v(x + 0.001, y + 2.60, hz - deep - 0.12), v(x + 0.1485, y + 2.625, hz + deep + 0.12), 0.001, coat(F::Wood, 0.33, 0.21, 0.11));
        }
        for i in 0..5 {
            let z = hz - deep - 0.12 + (2.0 * deep + 0.24) / 5.0 * f64::from(i);
            w.model.bears = false;
            w.block(v(hx - 1.42, y + 2.625, z - 0.03), v(hx + 1.42, y + 2.68, z + (2.0 * deep + 0.24) / 5.0), 0.004, coat(F::Asphalt, 0.09, 0.09, 0.09));
        }
    } else {
        w.block(v(hx - 1.3, y, hz - deep), v(hx + 1.3, y + 2.55, hz + deep), 0.004, brick);
        w.block(v(hx - 1.42, y + 2.55, hz - deep - 0.12), v(hx + 1.42, y + 2.68, hz + deep + 0.12), 0.01, coat(F::Asphalt, 0.09, 0.09, 0.09));
    }
    let hz = hz + deep - 1.9;
    w.block(v(hx - 0.45, y + 0.15, hz + 1.88), v(hx + 0.45, y + 2.15, hz + 1.94), 0.006, coat(F::OldPaint, 0.16, 0.20, 0.19));
    // chimneys with pots, vent pipes, a skylight, machinery
    for (x, z) in [(0.15 + 0.28, -d * 0.28), (wd - 0.43, -d * 0.72)] {
        if whole {
            framing::stack(w, p2(x - 0.30, z - 0.75), p2(x + 0.30, z + 0.75), y + 0.10, 2.1, single, s.seed + 80);
        } else {
            w.block(v(x - 0.30, y, z - 0.75), v(x + 0.30, y + 2.2, z + 0.75), 0.004, brick);
        }
        w.block(v(x - 0.36, y + 2.2, z - 0.81), v(x + 0.36, y + 2.34, z + 0.81), 0.012, cope);
        for k in -1..=1 {
            w.add(moved(lathe(&[p2(0.13, 0.0), p2(0.12, 0.35), p2(0.15, 0.42), p2(0.15, 0.47), p2(0.10, 0.47), p2(0.095, 0.0)], DVec3::ZERO, 16), DMat3::IDENTITY, v(x, y + 2.32, z + f64::from(k) * 0.48)), coat(F::Brick, 0.44, 0.20, 0.11));
        }
    }
    for k in 0..4 {
        let (x, z) = (0.8 + (wd - 1.6) * r(10 + k), -1.2 - (d - 2.4) * r(20 + k));
        w.add(tube(&[v(x, y, z), v(x, y + 0.6 + 0.5 * r(30 + k), z)], 0.055, 12), coat(F::Rust, 0.12, 0.10, 0.085));
    }
    let (sx, sz) = (wd * (0.68 - 0.3 * r(1)), -d * 0.22);
    w.block(v(sx - 1.0, y, sz - 0.9), v(sx + 1.0, y + 0.35, sz + 0.9), 0.006, coat(F::Rust, 0.10, 0.09, 0.08));
    for side in [-1.0, 1.0] {
        let turn = DMat3::from_rotation_x(side * 0.55);
        w.block_turned(v(sx, y + 0.60, sz + side * 0.46), v(1.96, 0.012, 1.06), 0.0, coat(F::OldGlass, 0.8, 0.85, 0.82), turn);
        for i in 0..=5 {
            w.block_turned(v(sx - 0.98 + 1.96 * f64::from(i) / 5.0, y + 0.61, sz + side * 0.46), v(0.03, 0.04, 1.08), 0.003, coat(F::Rust, 0.14, 0.13, 0.12), turn);
        }
    }
    if r(3) > 0.62 && s.storeys >= 5 {
        w.append(&water_tank(s.seed), v((hx + if hx > wd * 0.5 { -3.4 } else { 3.4 }).clamp(2.0, wd - 2.0), y + 0.1, -d * 0.62), r(5) * 1.5);
    }
}

/// The building as the street shows it: what nobody can see is left out or is one plain block.
#[must_use]
pub fn building(s: &BuildingSpec) -> Works {
    let mut w = make(s, false);
    crooked(&mut w, s, NEAR_ROOM);
    w
}

/// Triangles that the bent walls of a house on the street may take.
const NEAR_ROOM: usize = 24_000;

/// More than a hundred years on filled land: no wall is straight and no floor level any more.
fn crooked(w: &mut Works, s: &BuildingSpec, room: usize) {
    w.model.rumple_within(u64::from(s.seed), s.height().max(s.depth).max(s.width), 1.0, room);
}

/// The same building with everything it is made of, each piece a closed solid of one material:
/// three layers of brick, joists, boards, lath, plaster, iron, stairs. Looks the same from the
/// street and has many times the pieces, so make it for a house that is about to be taken apart.
#[must_use]
pub fn whole(s: &BuildingSpec) -> Works {
    let mut w = make(s, true);
    crate::solid::close(&mut w);
    crate::solid::shorten(&mut w, |f| match f {
        // joists reach from wall to wall in one length
        F::Wood => 8.0,
        F::Creosote | F::Asphalt => 1.7,
        _ => 3.05,
    });
    // which floor each piece is on, and a plan of every floor
    let f = s.floors();
    let (x0, x1, z0, z1) = (THICK, s.width - THICK, -s.depth + THICK, -THICK);
    w.model.storeys = f.windows(2).map(|h| foreplay_polyamour::building_model::Storey { outline: vec![p2(x0, -z1), p2(x1, -z1), p2(x1, -z0), p2(x0, -z0)], holes: vec![], elevation: h[0], height: h[1] - h[0] }).collect();
    let last = w.model.storeys.len().max(1) - 1;
    let on: Vec<u16> = w.model.boxes().iter().map(|b| f.partition_point(|y| *y <= b.center.y + 0.05).saturating_sub(1).min(last) as u16).collect();
    w.model.pieces.iter_mut().zip(on).for_each(|(p, k)| p.storey = k);
    crooked(&mut w, s, 400_000);
    w
}

fn make(s: &BuildingSpec, whole: bool) -> Works {
    let mut w = Works::default();
    let f = s.floors();
    let dress = |w: &mut Works, wide: f64, main: bool| {
        shop(w, s, wide, f[1], main, whole);
        match s.style {
            Style::Iron => iron_front(w, s, wide, main),
            Style::Loft | Style::Tenement => brick_front(w, s, wide, main, whole),
        }
    };
    dress(&mut w, s.width, true);
    let plain = of(F::Brickwork, if s.style == Style::Iron { common_brick(s.seed) } else { s.wall * 0.8 });
    let top = s.height();
    for (side, x, yaw) in [(s.right, s.width, FRAC_PI_2), (s.left, 0.0, -FRAC_PI_2)] {
        if side == Side::Street {
            let mut o = Works::default();
            dress(&mut o, s.depth, false);
            w.append(&o, v(x, 0.0, if yaw > 0.0 { 0.0 } else { -s.depth }), yaw);
        } else {
            let a = if yaw > 0.0 { x - 0.3 } else { x };
            if whole {
                let (from, to) = (p2(x, -0.11), p2(x, -s.depth));
                let (from, to) = if yaw > 0.0 { (from, to) } else { (to, from) };
                framing::plain_wall(&mut w, from, to, -1.6, top + 1.6 + 0.95, THICK, plain);
                continue;
            }
            w.block(v(a, -1.6, -s.depth), v(a + 0.3, top, -0.12), 0.002, plain);
        }
    }
    // the yard side: plain windows in plain brick
    let mut back = Works::default();
    let n = (s.width / 2.5).round().max(2.0) as usize;
    let b = s.width / n as f64;
    let size = p2(1.0, 1.8);
    let win = Window::new(&mut back, size, OpeningHead::Flat, [1, 1], -0.12);
    let mut holes = Vec::new();
    for k in 0..s.storeys {
        for i in 0..n {
            let at = v((i as f64 + 0.5) * b, f[k] + 0.95, 0.0);
            holes.push(opening_outline(at.x, at.y, size.x, size.y, OpeningHead::Flat, 2));
            back.block(at + v(-0.62, -0.11, -0.1), at + v(0.62, 0.0, 0.06), 0.006, coat(F::Bluestone, 0.28, 0.27, 0.25));
            back.block(at + v(-0.62, size.y, -0.1), at + v(0.62, size.y + 0.20, 0.012), 0.006, coat(F::Bluestone, 0.28, 0.27, 0.25));
            win.put(&mut back, at, s.sash, s.seed * 411 + (k * 40 + i) as u32);
        }
    }
    if whole {
        let (a, b, up) = (THICK, s.width - THICK, top + 0.95);
        let open: Vec<(DVec2, DVec2)> = holes.iter().map(|h| h.iter().fold((DVec2::MAX, DVec2::MIN), |a, q| (a.0.min(*q), a.1.max(*q)))).collect();
        back.append(&framing::panels(p2(a, -1.6), p2(b, up), &open, THICK, plain), DVec3::ZERO, 0.0);
    } else {
        back.add(pierced(&[p2(0.0, -1.6), p2(s.width, -1.6), p2(s.width, top), p2(0.0, top)], &holes, -0.30, 0.0), plain);
    }
    w.append(&back, v(s.width, 0.0, -s.depth), PI);
    rooms(&mut w, s, whole);
    if whole {
        timbers(&mut w, s);
    }
    roof(&mut w, s, whole);
    w
}

/// The same kind of house for the distance: right in size, colour, windows and roof, a few hundred
/// pieces in all.
#[must_use]
pub fn far_building(s: &BuildingSpec) -> Works {
    let mut w = Works::default();
    let f = s.floors();
    let top = s.height();
    let front = if s.style == Style::Iron { of(F::IronFront, s.wall) } else { of(F::Brickwork, s.wall) };
    let side = of(F::Brickwork, if s.style == Style::Iron { common_brick(s.seed) } else { s.wall * 0.8 });
    let pitch = if s.style == Style::Tenement { 1.9 } else { 2.35 };
    for (yaw, c) in [(0.0, front), (PI, side)] {
        let mut o = Works::default();
        let n = (s.width / pitch).round().max(2.0) as usize;
        let b = s.width / n as f64;
        let size = if yaw > 0.0 { p2(1.0, 1.8) } else if s.style == Style::Tenement { p2(0.98, 1.86) } else { p2(b - 0.55, 2.5) };
        let pane = o.shape(soft_box(v(-size.x * 0.5, 0.0, -0.20), v(size.x * 0.5, size.y, -0.16), 0.0), F::Enamel);
        let bars = o.shape(sash_window(size.x, size.y, OpeningHead::Flat, [1, 1], -0.10).swap_remove(0).1, F::IronFront);
        let mut holes = Vec::new();
        for k in 0..s.storeys {
            for i in 0..n {
                let at = v((i as f64 + 0.5) * b, f[k] + 0.75, 0.0);
                holes.push(opening_outline(at.x, at.y, size.x, size.y, OpeningHead::Flat, 2));
                let q = luck(s.seed + k as u32 * 31, i as u32) as f32;
                o.stand(pane, coat(F::Enamel, 0.020 + 0.05 * q * q, 0.024 + 0.05 * q * q, 0.028 + 0.04 * q * q), at, 0.0);
                o.stand(bars, of(F::IronFront, s.sash), at, 0.0);
            }
        }
        o.add(pierced(&[p2(0.0, -4.0), p2(s.width, -4.0), p2(s.width, top), p2(0.0, top)], &holes, -0.30, 0.0), c);
        if yaw == 0.0 {
            crown(&mut o, s, s.width, top - 0.3, &(0..=n).map(|i| i as f64 * b).collect::<Vec<_>>(), 0.75, 1.1);
        }
        w.append(&o, if yaw > 0.0 { v(s.width, 0.0, -s.depth) } else { DVec3::ZERO }, yaw);
    }
    for x in [0.0, s.width - 0.3] {
        w.block(v(x, -4.0, -s.depth), v(x + 0.3, top, -0.3), 0.0, side);
    }
    roof(&mut w, s, false);
    w
}
