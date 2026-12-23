// SPDX-License-Identifier: MPL-2.0
//! Drawings of stems, leaves and flowers, for pictures in mosaic and for carving.

use crate::works::{Coat, Finish as F, luck};
use bevy_math::DVec2;
use std::f64::consts::{PI, TAU};

fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}

/// Strokes and leaves painted one over the other; stones ask which colour they take.
#[derive(Default)]
pub(crate) struct Cartoon {
    strokes: Vec<(Vec<DVec2>, Vec<f64>, Coat, DVec2, DVec2)>,
}

/// A shade that differs a little from stone to stone.
pub(crate) fn ground(p: DVec2, c: Coat) -> Coat {
    let i = (luck((p.x * 9973.0) as i32 as u32, (p.y * 9973.0) as i32 as u32) * 2.999) as i32;
    let q = [0.72, 1.0, 1.45][i as usize];
    Coat { color: c.color * q, ..c }
}

impl Cartoon {
    pub(crate) fn stroke(&mut self, line: Vec<DVec2>, wide: Vec<f64>, c: Coat) {
        let most = wide.iter().copied().fold(0.0, f64::max);
        let lo = line.iter().copied().fold(DVec2::MAX, DVec2::min) - most;
        let hi = line.iter().copied().fold(DVec2::MIN, DVec2::max) + most;
        self.strokes.push((line, wide, c, lo, hi));
    }
    /// Pointed leaf from `a` to `b`, bent to one side.
    pub(crate) fn leaf(&mut self, a: DVec2, b: DVec2, wide: f64, bend: f64, c: Coat) {
        let n = 10;
        let side = (b - a).perp() * bend;
        let line = (0..=n).map(|i| { let t = f64::from(i) / f64::from(n); a.lerp(b, t) + side * (PI * t).sin() }).collect();
        let w = (0..=n).map(|i| { let t = f64::from(i) / f64::from(n); wide * 0.5 * (PI * t.powf(0.7)).sin().max(0.05) }).collect();
        self.stroke(line, w, c);
    }
    pub(crate) fn dot(&mut self, p: DVec2, r: f64, c: Coat) {
        self.stroke(vec![p, p + p2(1e-4, 0.0)], vec![r, r], c);
    }
    pub(crate) fn flower(&mut self, p: DVec2, r: f64, petals: u32, turn: f64, c: Coat, heart: Coat) {
        for i in 0..petals {
            let d = DVec2::from_angle(turn + TAU * f64::from(i) / f64::from(petals));
            self.leaf(p + d * r * 0.12, p + d * r, r * 0.62, 0.0, c);
        }
        self.dot(p, r * 0.27, heart);
    }
    pub(crate) fn at(&self, p: DVec2) -> Option<Coat> {
        self.strokes.iter().rev().find(|(line, wide, _, lo, hi)| {
            p.cmpge(*lo).all() && p.cmple(*hi).all() && line.windows(2).enumerate().any(|(i, q)| {
                let d = q[1] - q[0];
                let t = ((p - q[0]).dot(d) / d.length_squared().max(1e-12)).clamp(0.0, 1.0);
                p.distance(q[0] + d * t) < wide[i] + (wide[i + 1] - wide[i]) * t
            })
        }).map(|s| if s.2.finish == F::Gilt { s.2 } else { ground(p, s.2) })
    }
    /// The same drawing as carved work: how far it stands out at a place, at most `most`.
    pub(crate) fn height(&self, p: DVec2, most: f64) -> f64 {
        // as high as it is broad, up to the broadest
        let broad = self.strokes.iter().flat_map(|s| &s.1).copied().fold(1e-6, f64::max) * 0.85;
        self.strokes.iter().filter(|s| p.cmpge(s.3).all() && p.cmple(s.4).all()).map(|(line, wide, ..)| {
            let (x, r) = line.windows(2).enumerate().map(|(i, q)| {
                let d = q[1] - q[0];
                let t = ((p - q[0]).dot(d) / d.length_squared().max(1e-12)).clamp(0.0, 1.0);
                let r = (wide[i] + (wide[i + 1] - wide[i]) * t).max(1e-6);
                (p.distance(q[0] + d * t) / r, r)
            }).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((1.0, 1e-6));
            // round, with a furrow along the middle of what is broad enough to be a leaf
            let round = (1.0 - x * x).max(0.0).sqrt();
            round * (r / broad).min(1.0).powf(0.6) - if r > broad * 0.8 { 0.30 * (1.0 - x * 3.0).max(0.0) } else { 0.0 }
        }).fold(0.0, f64::max) * most
    }
    /// The same as a thing of its own, laid on a ground: beside the drawing it slopes away, down to
    /// `deep` under it, so that only the drawing shows.
    pub(crate) fn raised(&self, p: DVec2, most: f64, deep: f64) -> f64 {
        let off = self.strokes.iter().filter(|s| p.cmpge(s.3 - deep).all() && p.cmple(s.4 + deep).all()).map(|(line, wide, ..)| {
            line.windows(2).enumerate().map(|(i, q)| {
                let d = q[1] - q[0];
                let t = ((p - q[0]).dot(d) / d.length_squared().max(1e-12)).clamp(0.0, 1.0);
                p.distance(q[0] + d * t) - (wide[i] + (wide[i + 1] - wide[i]) * t)
            }).fold(f64::MAX, f64::min)
        }).fold(deep, f64::min);
        if off > 0.0 { -off } else { self.height(p, most) }
    }
    /// A stem that rolls itself up from `from`, first heading along `head`; `way` is the side it
    /// turns to. Leaves grow outside, a flower sits in its heart.
    pub(crate) fn scroll(&mut self, from: DVec2, head: f64, r: f64, way: f64, rounds: f64, [green, sea, gilt, ivory, amber]: [Coat; 5], bloom: Coat) {
        self.scroll_thin(from, head, r, way, rounds, [green, sea, gilt, ivory, amber], bloom, 1.0);
    }

    /// The same with stems and leaves for a drawing `size` times as large.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scroll_thin(&mut self, from: DVec2, head: f64, r: f64, way: f64, rounds: f64, [green, sea, gilt, ivory, amber]: [Coat; 5], bloom: Coat, size: f64) {
        let n = 64;
        let (mut p, mut a) = (from, head);
        let mut line = vec![p];
        let long = r * TAU * rounds * 0.56;
        let step = long / f64::from(n);
        let mut marks = Vec::new();
        for i in 0..n {
            let t = f64::from(i) / f64::from(n);
            let now = r * (1.0 - 0.80 * t);
            a += way * step / now;
            p += DVec2::from_angle(a) * step;
            line.push(p);
            if i % 8 == 4 && t < 0.88 {
                marks.push((p, a, now));
            }
        }
        let wide = (0..=n).map(|i| (0.021 - 0.010 * f64::from(i) / f64::from(n)) * size).collect();
        for (j, (q, a, r)) in marks.iter().enumerate() {
            let out = DVec2::from_angle(a - way * 0.95);
            let l = (r * 0.52).clamp(0.07 * size, 0.19 * size);
            self.leaf(*q, *q + out * l, l * 0.46, -way * 0.16, if j % 2 == 0 { sea } else { green });
            let inn = DVec2::from_angle(a + way * 0.8);
            self.leaf(*q, *q + inn * l * 0.55, l * 0.26, way * 0.16, gilt);
        }
        self.stroke(line, wide, gilt);
        self.flower(p, r * 0.36, 7, head, bloom, gilt);
        self.flower(p, r * 0.17, 5, head + 0.3, ivory, amber);
    }
}
pub(crate) fn bright(c: Coat) -> Coat {
    Coat { color: c.color * 2.4, ..c }
}
