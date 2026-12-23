// SPDX-License-Identifier: MPL-2.0
//! Things a driver sees and touches: dials, air vents, knobs, buttons, lids and steering wheels,
//! laid on any surface of a dash, console or door.
//!
//! Drawings are in metres on a [`Face`]: `u` to the right as one looks at it, `v` up, and heights
//! stand out of it towards the eye.

use crate::heavy::letters;
use crate::kit::{ellipse, turned};
use crate::shape::{ease, Curve, Mesh};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// A surface to lay things on.
pub(crate) struct Face<'a>(pub &'a dyn Fn(f32, f32) -> Vec3);

impl Face<'_> {
    /// The place at `u`, `v`, and which way is out.
    pub(crate) fn spot(&self, u: f32, v: f32) -> (Vec3, Vec3) {
        let e = 0.002;
        let (p, f) = (self.0(u, v), self.0);
        (p, (f(u + e, v) - f(u - e, v)).cross(f(u, v + e) - f(u, v - e)).normalize_or(Vec3::Y))
    }

    /// A drawing with its own `x`, `y` and height, bent onto the surface.
    pub(crate) fn lay(&self, m: Mesh) -> Mesh {
        m.map(|p| {
            let (q, n) = self.spot(p.x, p.y);
            q + n * p.z
        })
    }

    /// A panel with round corners. `edge` runs inwards as (from the outline, height); with `full`
    /// the last height goes on across the middle.
    pub(crate) fn tile(&self, mid: [f32; 2], half: [f32; 2], corner: f32, edge: &[[f32; 2]], full: bool) -> Mesh {
        let mid = Vec2::from(mid);
        // each quarter: round a corner, then along a side
        let n = 96;
        let ring = |d: f32| {
            let (h, r) = (Vec2::from(half) - d, (corner - d).max(0.0006));
            let r = r.min(h.min_element());
            (0..=n).map(|i| {
                let q = i % n;
                let (quarter, k) = (q / 24, (q % 24) as f32);
                let round = |quarter: usize, k: f32| {
                    let s = [Vec2::ONE, Vec2::new(-1.0, 1.0), -Vec2::ONE, Vec2::new(1.0, -1.0)][quarter % 4];
                    mid + s * (h - r) + r * Vec2::from_angle((quarter as f32 + k) * PI * 0.5)
                };
                if k <= 12.0 { round(quarter, k / 12.0) } else { round(quarter, 1.0).lerp(round(quarter + 1, 0.0), (k - 12.0) / 12.0) }
            }).collect::<Vec<_>>()
        };
        let mut rows: Vec<Vec<Vec3>> = edge.iter().map(|e| ring(e[0]).iter().map(|p| p.extend(e[1])).collect()).collect();
        if full {
            let last = rows[rows.len() - 1].clone();
            // enough rings for it to follow a curved surface
            let n = (half[0].max(half[1]) / 0.012).ceil().max(2.0);
            for k in (0..n as usize).rev().map(|i| i as f32 / n) {
                rows.push(last.iter().map(|p| (mid + (p.truncate() - mid) * k).extend(p.z)).collect());
            }
        }
        let l = rows.len() - 1;
        self.lay(Mesh::grid(l, n, |s, t| rows[(s * l as f32).round() as usize][(t * n as f32).round() as usize]))
    }

    /// A lid or a panel let in, `up` high with a soft edge.
    pub(crate) fn lid(&self, mid: [f32; 2], half: [f32; 2], corner: f32, up: f32) -> Mesh {
        let e = (up * 0.8).min(half[0].min(half[1]) * 0.5);
        self.tile(mid, half, corner, &[[0.0, -0.004], [0.0, up - e], [e * 0.29, up - e * 0.29], [e, up]], true)
    }

    /// A frame `wide` across round a hole.
    pub(crate) fn frame(&self, mid: [f32; 2], half: [f32; 2], corner: f32, wide: f32, up: f32) -> Mesh {
        self.tile(mid, half, corner, &[[0.0, -0.003], [0.0, up * 0.5], [wide * 0.25, up], [wide * 0.7, up], [wide, up * 0.4], [wide, -0.003]], false)
    }

    /// Part of a ring, from one angle to another (radians, from the right, upwards).
    pub(crate) fn arc(&self, mid: [f32; 2], r: [f32; 2], from: f32, to: f32, up: f32) -> Mesh {
        let n = (((to - from).abs() * 14.0) as usize).max(2);
        self.lay(Mesh::grid(1, n, |s, t| (Vec2::from(mid) + Vec2::from_angle(from + (to - from) * t) * (r[0] + (r[1] - r[0]) * (1.0 - s))).extend(up)))
    }

    pub(crate) fn text(&self, text: &str, mid: [f32; 2], tall: f32, up: f32) -> Mesh {
        letters(text, tall, tall * 0.14, |x, y| {
            let (p, n) = self.spot(mid[0] + x, mid[1] + y);
            (p + n * up, n)
        })
    }

    /// A round knob with a flat grip across it; the second mesh is the white line on it.
    pub(crate) fn knob(&self, mid: [f32; 2], r: f32, tall: f32, turn: f32) -> (Mesh, Mesh) {
        let (p, n) = self.spot(mid[0], mid[1]);
        let body = turned(p, n, &[[0.0, r], [tall * 0.45, r * 0.97], [tall * 0.55, r * 0.90], [tall * 0.55, 0.0]], 40);
        let d = Vec2::from_angle(turn);
        let grip = Mesh::block(Vec3::new(r * 0.90, r * 0.24, tall * 0.5), r * 0.10);
        let grip = self.lay(grip.map(|q| (Vec2::from(mid) + d * q.x + d.perp() * q.y).extend(q.z + tall * 0.5)));
        let line = Mesh::block(Vec3::new(r * 0.26, r * 0.055, 0.0004), 0.0002);
        (body.with(&grip), self.lay(line.map(|q| (Vec2::from(mid) + d * (q.x - r * 0.62) + d.perp() * q.y).extend(q.z + tall + 0.0002))))
    }

    /// An air vent: slats and the tab that turns them, in a frame; and the dark behind.
    pub(crate) fn vent(&self, mid: [f32; 2], half: [f32; 2], slats: usize) -> (Mesh, Mesh) {
        let [u, v] = mid;
        let dark = self.tile(mid, half, 0.008, &[[0.0, 0.0015]], true);
        let mut m = self.frame(mid, [half[0] + 0.004, half[1] + 0.004], 0.010, 0.005, 0.012);
        for i in 0..slats {
            let y = v + half[1] * (2.0 * (i as f32 + 0.5) / slats as f32 - 1.0);
            // each leans, so that one looks onto its upper side
            m.add(&self.lay(Mesh::block(Vec3::new(half[0], 0.0011, 0.0045), 0.0009).map(|q| Vec3::new(u + q.x, y + q.y + (q.z) * 0.45, 0.0065 + q.z))));
        }
        for i in 0..6 {
            let x = u + half[0] * (2.0 * (i as f32 + 0.5) / 6.0 - 1.0);
            m.add(&self.lay(Mesh::block(Vec3::new(0.0008, half[1], 0.0012), 0.0006).map(|q| Vec3::new(x + q.x, v + q.y, 0.0028 + q.z))));
        }
        m.add(&self.lay(Mesh::block(Vec3::new(0.0095, 0.0042, 0.004), 0.0025).map(|q| Vec3::new(u + q.x, v + q.y, 0.013 + q.z))));
        (m, dark)
    }
}

/// What a dial has on it.
pub(crate) struct Gauge<'a> {
    pub mid: [f32; 2],
    pub r: f32,
    /// Angle of the first and the last mark, in radians from the right, upwards.
    pub sweep: [f32; 2],
    /// Marks, and thin ones between two of them.
    pub marks: usize,
    pub fine: usize,
    pub words: &'a [&'a str],
    /// Share of the sweep from which it is red.
    pub red: f32,
    /// Where the hand stands, as a share of the sweep.
    pub hand: f32,
}

/// Meshes of a set of dials, by what they are made of.
#[derive(Default)]
pub(crate) struct Dials {
    pub marks: Mesh,
    pub red: Mesh,
    pub hands: Mesh,
    pub hubs: Mesh,
}

impl Dials {
    pub(crate) fn add(&mut self, on: &Face, g: &Gauge) {
        let to = |s: f32| g.sweep[0] + (g.sweep[1] - g.sweep[0]) * s;
        let mid = Vec2::from(g.mid);
        let n = (g.marks - 1) * (g.fine + 1);
        let r = g.r;
        // a broad band cut by the marks, as on lit dials
        for i in 0..n {
            let cut = 0.0011 / r / (g.sweep[1] - g.sweep[0]).abs();
            let (a, z) = (i as f32 / n as f32 + cut, (i + 1) as f32 / n as f32 - cut);
            let band = on.arc(g.mid, [r * 0.89, r], to(z), to(a), 0.0008);
            if a >= g.red { self.red.add(&band); } else { self.marks.add(&band); }
        }
        for i in 0..g.marks {
            let d = Vec2::from_angle(to(i as f32 / (g.marks - 1) as f32));
            let bar = Mesh::block(Vec3::new(r * 0.045, r * 0.012, 0.0002), 0.0001);
            self.marks.add(&on.lay(bar.map(|q| (mid + d * (r * 0.84 + q.x) + d.perp() * q.y).extend(0.0008 + q.z))));
        }
        for (i, w) in g.words.iter().enumerate() {
            if !w.is_empty() {
                let p = mid + Vec2::from_angle(to(i as f32 / (g.words.len() - 1) as f32)) * r * 0.68;
                self.marks.add(&on.text(w, p.into(), r * 0.135, 0.0));
            }
        }
        let d = Vec2::from_angle(to(g.hand));
        let hand = Mesh::block(Vec3::new(r * 0.46, 1.0, 0.0006), 0.0003);
        self.hands.add(&on.lay(hand.map(|q| {
            let s = (q.x / (r * 0.46) + 1.0) * 0.5;
            (mid + d * (r * 0.92 * s) + d.perp() * q.y * r * (0.040 - 0.026 * s)).extend(0.0045 + q.z)
        })));
        let (p, o) = on.spot(g.mid[0], g.mid[1]);
        self.hubs.add(&turned(p, o, &[[0.0, r * 0.17], [0.006, r * 0.15], [0.007, r * 0.12], [0.007, 0.0]], 32));
    }
}

/// A steering wheel with a soft middle that hides an airbag, drawn in its own plane.
pub(crate) struct Wheel<'a> {
    /// Radius of the middle of the rim, and half its thickness across and through.
    pub r: f32,
    pub grip: [f32; 2],
    /// Right half of the pad's outline, from the top down.
    pub pad: &'a [[f32; 2]],
    /// How far it swells.
    pub swell: f32,
    /// Right-hand spokes: from the pad to the rim, and half the width at either end.
    pub spokes: &'a [([f32; 2], [f32; 2], [f32; 2])],
}

impl Wheel<'_> {
    /// Rim with its spokes, and the pad.
    pub(crate) fn meshes(&self, on: &Face) -> (Mesh, Mesh) {
        let (o, n) = on.spot(0.0, 0.0);
        let ring: Vec<Vec3> = (0..128).map(|i| on.0(self.r * (i as f32 / 128.0 * TAU).cos(), self.r * (i as f32 / 128.0 * TAU).sin())).collect();
        let mut rim = Mesh::sweep(&ring, &ellipse(self.grip[0], self.grip[1], 20), true, true, |_| n, |_| 1.0);
        for (a, z, w) in self.spokes {
            for side in [1.0f32, -1.0] {
                let (a, z) = (Vec2::new(a[0] * side, a[1]), Vec2::new(z[0] * side, z[1]));
                let across = (z - a).normalize().perp();
                let m = Mesh::grid(24, 32, |s, t| {
                    let (k, c) = (t * TAU).sin_cos();
                    let f = |v: f32| v.signum() * v.abs().powf(0.75);
                    // waisted, then spread out along the rim
                    let half = w[0] + (w[1] - w[0]) * s.powi(3);
                    let thick = 0.010 + 0.003 * s;
                    (a.lerp(z, s) + across * f(c) * half).extend(f(k) * thick - 0.014 * (1.0 - s).powi(2))
                });
                rim.add(&on.lay(if side > 0.0 { m } else { m.flipped() }));
            }
        }
        let mut keys: Vec<[f32; 2]> = self.pad.to_vec();
        keys.extend(self.pad.iter().rev().skip(1).map(|p| [-p[0], p[1]]));
        let line = Curve::new(&keys);
        let mid = Vec2::new(0.0, 0.5 * (self.pad[0][1] + self.pad[self.pad.len() - 1][1]));
        let pad = Mesh::grid(36, 120, |s, t| {
            let k = (s / 0.86).min(1.0);
            let p = mid.lerp(Vec2::from(line.at(line.len() * (1.0 - t))), 1.0 - 0.035 * (1.0 - ease(0.86, 0.93, s)));
            let p = mid + (p - mid) * k;
            p.extend(self.swell * (1.0 - k.powi(4)) + 0.004 - 0.030 * ease(0.86, 1.0, s).powi(2))
        });
        debug_assert!(o.is_finite());
        (rim, on.lay(pad))
    }
}
