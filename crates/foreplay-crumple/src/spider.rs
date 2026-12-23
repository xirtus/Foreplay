// SPDX-License-Identifier: MPL-2.0
//! Open two-seaters with the engine in front, as they were built around 1960: a frame of its own
//! under a light body, a screen that stands free, and nothing overhead. A car gives its skin and a
//! few places on it; frame, tub, running gear and what every such body is hung from come from here.

use crate::damask_v2::ring;
use crate::kit::{Bench, Finish, Tyre, blob, boxed, ellipse, laminated, rod, turned};
use crate::roadster::wire_wheel;
use crate::shape::{Curve, Mesh, ease, path};
use crate::tailor::{Bucket, Form, Leg, battery, fold, hot, mild, motor, radiator, servo, shoe, silencer, tip, wishbones};
use crate::vehicle::Matter;
use crate::works::{bead, beam};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub(crate) const GAP: f32 = 0.0022;
type Zone = fn(Vec3) -> f32;

/// The frame and the tub on it. Every `x` is behind the nose, every `z` above the road.
#[derive(Clone, Copy)]
pub(crate) struct Spider {
    pub form: Form,
    /// x of the panel that carries the radiator, of the bulkhead, of the posts the doors hang on
    /// and shut on, of the wall behind the seats, and of the end of the frame.
    pub front: f32,
    pub wall: f32,
    pub hinge: f32,
    pub post: f32,
    pub seat: f32,
    pub back: f32,
    pub floor: f32,
    /// Heights of the beam under the screen, of the body beside the seats, of the boot floor, and
    /// of the top of the radiator panel.
    pub cowl: f32,
    pub belt: f32,
    pub boot: f32,
    pub brow: f32,
    /// The long rails at the nose, beside the people and at the tail: distance from the middle, height.
    pub rails: [[f32; 2]; 3],
    /// Half the width and half the height of a rail; round ones are tubes.
    pub rail: [f32; 2],
    pub round: bool,
    pub rail_mm: f32,
    pub tunnel: f32,
    pub track: [f32; 2],
    pub tyre: Tyre,
    /// What the inside of the body is made of, its thickness, and its weight against a large one in steel.
    pub inner: (fn() -> Matter, f32),
    pub kg: f32,
    /// Where bumper brackets end: x, y, z ahead and behind.
    pub bumpers: [[f32; 3]; 2],
}

impl Spider {
    pub fn c(&self, x: f32, y: f32, z: f32) -> Vec3 { self.form.c(x, y, z) }

    /// A place `d` inside the side of the body.
    pub fn edge(&self, x: f32, z: f32, d: f32) -> Vec3 { self.c(x, self.form.side(x, z, 0.0).x - d, z) }

    pub fn floor_at(&self, x: f32, y: f32) -> f32 {
        let t = self.tunnel;
        self.floor + 0.20 * ease(t + 0.06, t - 0.01, y.abs()) * (1.0 - 0.25 * ease(self.wall, self.seat, x)) + 0.12 * ease(self.wall + 0.20, self.wall, x) * ease(t, t + 0.06, y.abs())
    }

    /// The middle line of a long rail.
    fn rail_line(&self) -> Vec<Vec3> {
        let [[y0, z0], [y1, z1], [y2, z2]] = self.rails;
        let (ax, rx, w) = (self.form.axle, self.form.rear, self.wall);
        let m = |a: f32, b: f32, t: f32| a + (b - a) * t;
        [[self.front - 0.10, y0, z0 + 0.012], [ax - 0.30, y0, z0], [ax + 0.12, y0, z0 - 0.008], [w - 0.14, m(y0, y1, 0.35), m(z0, z1, 0.55)], [w + 0.14, y1, z1], [w + 0.45, y1, z1], [rx - 0.95, y1, z1], [rx - 0.62, y1, z1], [rx - 0.33, m(y1, y2, 0.7), m(z1, z2, 0.62)], [rx - 0.08, y2, z2], [rx + 0.22, y2, z2], [self.back, y2, z2 - 0.015]]
            .iter().map(|p| self.c(p[0], p[1], p[2])).collect()
    }

    /// The rail at `x`.
    pub fn rail_at(&self, x: f32) -> Vec3 {
        let l = path(&self.rail_line(), 0.02);
        let z = self.form.axle - x;
        l.iter().copied().min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs())).unwrap_or_default()
    }

    pub fn build(&self, b: &mut Bench) {
        let f = self.form;
        let (hot, k) = (hot(), self.kg);
        let (cloth, mm) = self.inner;
        let skin = cloth();
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (ax, rx, w, fl) = (f.axle, f.rear, self.wall, self.floor);
        let u = Finish::Under;
        let frame = Finish::Black;
        let [rw, rh] = self.rail;
        let bar = |l: &[Vec3], a: f32, h: f32| if self.round { Mesh::tube(&path(l, 0.03), a, 20) } else { beam(l, a, h) };
        b.stage = 0;
        b.sheet("frame rail ~", bar(&self.rail_line(), rw, rh), frame, self.rail_mm, 34.0 * k, &hot);
        let y_in = |x: f32| self.rail_at(x);
        let across = |x: f32, dz: f32, dip: f32| { let p = y_in(x); vec![Vec3::new(-p.x, p.y + dz, p.z), Vec3::new(-0.5 * p.x, p.y + dz - dip, p.z), Vec3::new(0.5 * p.x, p.y + dz - dip, p.z), Vec3::new(p.x, p.y + dz, p.z)] };
        for (n, x, dz, dip, half, kg) in [("front crossmember", ax + 0.01, -0.030, 0.045, [0.075, 0.034], 13.0), ("nose crossmember", self.front - 0.06, 0.0, 0.0, [0.025, 0.025], 3.0), ("gearbox crossmember", w + 0.30, -0.012, 0.0, [0.045, 0.018], 4.5), ("centre crossmember", rx - 0.60, 0.0, 0.0, [0.035, 0.030], 5.0), ("rear crossmember", rx + 0.02, 0.012, 0.0, [0.050, 0.030], 7.0), ("tail crossmember", self.back - 0.03, 0.0, 0.0, [0.028, 0.028], 4.0)] {
            b.sheet(n, beam(&across(x, dz, dip), half[0], half[1]), frame, 2.4, kg * k, &hot);
            b.weld(n, "frame rail ~", half[0] + rw + 0.03, 0.025, 16.0);
        }
        // arms that carry the body: from the rail out to the sill
        for (i, x) in [(w + 0.10).max((self.hinge - 0.10).min(w + 0.20) + 0.02), 0.5 * (w + self.post) + 0.10, rx - 0.56].into_iter().enumerate() {
            let (p, q) = (y_in(x), self.edge(x, fl + 0.02, 0.115));
            let q = Vec3::new(q.x.max(p.x + 0.05), fl - 0.022, q.z);
            let n = format!("body arm {} ~", i + 1);
            b.sheet(&n, beam(&[Vec3::new(p.x - 0.01, p.y, p.z), p.lerp(q, 0.5), q], 0.022, 0.018), frame, 2.4, 1.6 * k, &hot);
            b.weld(&n, "frame rail ~", 0.03 + rw, 0.02, 13.0);
            b.weld(&n, "floor", 0.07, 0.03, 9.0);
            b.weld(&n, "sill ~", 0.11, 0.03, 9.0);
        }

        // the tub
        b.stage = 1;
        let swage = |y: f32, e: f32| 0.005 * ((y * 30.0).sin() * 3.0).clamp(-1.0, 1.0) * e;
        let wide = |x: f32| self.edge(x, fl + 0.06, 0.080).x;
        let s1 = self.seat;
        b.sheet("floor", Mesh::grid(((s1 - w) / 0.022) as usize, 74, |s, t| {
            let x = w + (s1 - w) * s;
            let y = wide(x.max(w + 0.05)) * (2.0 * t - 1.0);
            f.c(x, y, self.floor_at(x, y) + swage(y, ease(self.tunnel + 0.09, self.tunnel + 0.13, y.abs()) * ease(0.66, 0.60, y.abs()) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s)))
        }), u, mm, 24.0 * k, &skin);
        let sill = |x: f32| self.edge(x, fl + 0.055, 0.060);
        let (a0, a1) = ((self.hinge - 0.10).min(w + 0.20), self.post + 0.10);
        b.sheet("sill ~", beam(&[sill(a0), sill(0.5 * (a0 + a1)), sill(a1)], 0.036, 0.060), u, 1.4, 12.0 * k, &hot);
        let wall = |x: f32, lo: f32, hi: f32, d: f32| Mesh::grid(((hi - lo) / 0.018) as usize, 70, move |s, t| {
            let e = ease(0.0, 0.08, s) * ease(1.0, 0.92, s);
            let z = lo + (hi - lo) * s;
            let y = f.side(x, z.min(self.belt - 0.12), 0.0).x - d;
            // its upper edge follows the skin down at the sides
            let z = z.min(f.top(x, y * (2.0 * t - 1.0).abs(), 0.0).y - 0.030);
            f.c(x + 0.006 * ((s * (hi - lo) * 60.0).sin() * 3.0).clamp(-1.0, 1.0) * e, y * (2.0 * t - 1.0), z)
        });
        b.sheet("bulkhead", wall(w, fl + 0.115, self.cowl - 0.030, 0.085), Finish::Paint, mm, 11.0 * k, &skin);
        let e = f.tuck(c(self.hinge - 0.02, 0.95, self.cowl - 0.050), 0.070);
        let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
        let under = |x: f32, y: f32, z: f32| c(x, y, z.min(f.top(x, y.abs(), 0.0).y - 0.040));
        let bow = [flip(e), under(w + 0.12, -0.40, self.cowl - 0.038), under(w + 0.075, 0.0, self.cowl - 0.034), under(w + 0.12, 0.40, self.cowl - 0.038), e];
        b.sheet("scuttle beam", beam(&bow, 0.040, 0.026), u, 1.3, 8.0 * k, &hot);
        let post = |l: Vec<Vec3>, w: f32, d: f32| Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0);
        let h = self.hinge;
        let tip = (self.cowl - 0.08).min(f.top(h - 0.05, 0.52, 0.0).y - 0.040);
        b.sheet("hinge post ~", post(vec![self.edge(h, fl + 0.06, 0.066), self.edge(h, fl + 0.30, 0.060), self.edge(h, tip, 0.075)], 0.028, 0.042), u, 1.6, 6.0 * k, &hot);
        let p = self.post + 0.055;
        b.sheet("lock post ~", post(vec![self.edge(p, fl + 0.06, 0.066), self.edge(p, fl + 0.30, 0.060), self.edge(p + 0.01, self.belt - 0.09, 0.078)], 0.026, 0.040), u, 1.6, 5.0 * k, &hot);
        b.sheet("seat wall", Mesh::grid(30, 70, |s, t| {
            let z = fl + 0.01 + (self.belt - 0.055 - fl - 0.01) * s;
            let y = (self.edge(s1, z.max(fl + 0.1), 0.10).x) * (2.0 * t - 1.0);
            let hump = if z < self.floor_at(s1, y) { self.floor_at(s1, y) } else { z };
            c(s1 + 0.09 * s, y, hump)
        }), u, mm, 7.0 * k, &skin);
        let r = self.edge(s1 + 0.09, self.belt - 0.085, 0.080);
        b.sheet("deck beam", beam(&[flip(r), c(s1 + 0.10, -0.35, self.belt - 0.050), c(s1 + 0.10, 0.0, self.belt - 0.045), c(s1 + 0.10, 0.35, self.belt - 0.050), r], 0.026, 0.018), u, 1.2, 4.0 * k, &hot);
        let ry = self.rails[2][0] + 0.055;
        let end = self.back - 0.01;
        b.sheet("boot floor", Mesh::grid(((end - s1) / 0.02) as usize, 60, |s, t| {
            let x = s1 + 0.05 + (end - s1 - 0.05) * s;
            let y = (ry + 0.07).min(self.edge(x.min(end - 0.03), self.boot + 0.04, 0.060).x) * (2.0 * t - 1.0);
            let axle = 0.075 * ease(rx - 0.34, rx - 0.16, x) * ease(rx + 0.34, rx + 0.16, x);
            c(x, y, self.boot + axle + swage(y, ease(0.0, 0.05, s) * ease(1.0, 0.95, s)))
        }), u, mm, 10.0 * k, &skin);
        let hub = self.tyre.hub;
        let arch = |x: f32, y0: f32, rw: f32, rh: f32| Mesh::grid(46, 14, move |s, t| {
            let (co, n) = ((s * PI).cos(), (s * PI).sin().max(0.0));
            let (xx, z) = (x - rw * co.signum() * co.abs().powf(0.80), hub - 0.02 + rh * n.powf(0.80));
            let y1 = (f.side(xx, z, 0.0).x - 0.020).max(y0 + 0.02);
            f.c(xx, y0 + (y1 - y0) * t, z)
        }).with(&Mesh::grid(46, 12, move |s, t| {
            let (co, n) = ((s * PI).cos(), (s * PI).sin().max(0.0));
            f.c(x - rw * co.signum() * co.abs().powf(0.80), y0, hub - 0.02 + rh * n.powf(0.80) * t)
        })).weld(1e-4);
        let r = self.tyre.r;
        b.sheet("rear wheelhouse ~", arch(rx, (self.track[1] * 0.5 - self.tyre.wide * 0.5 - 0.050).min(ry + 0.06), r + 0.055, r + 0.040), u, mm, 4.5 * k, &skin);
        let ay = self.track[0] * 0.5 - self.tyre.wide * 0.5 - 0.075;
        b.sheet("front wheelhouse ~", arch(ax, ay, r + 0.050, r + 0.035), Finish::Black, mm, 3.5 * k, &skin);
        let (i0, i1) = (self.front + 0.01, w - 0.010);
        b.sheet("inner wing ~", Mesh::grid(48, 24, |s, t| {
            let x = i0 + (i1 - i0) * s;
            let hi = f.top(x, ay + 0.02, 0.0).y - 0.045;
            let lo = self.rails[0][1] + 0.05;
            if t < 0.72 { c(x, ay - 0.012, lo + (hi - lo) * t / 0.72) } else {
                let out = (self.edge(x, hi - 0.02, 0.045).x).max(ay + 0.02);
                c(x, ay - 0.012 + (out - ay + 0.012) * (t - 0.72) / 0.28, hi)
            }
        }), Finish::Paint, mm, 6.0 * k, &skin);
        let (lo, hi) = (self.rails[0][1] - 0.04, self.brow);
        let sy = self.edge(self.front, 0.5 * (lo + hi), 0.080).x.min(ay + 0.10);
        let support = Mesh::grid(28, 70, |s, t| c(self.front, sy * (2.0 * t - 1.0), lo + (hi - lo) * s)).drop(|p| (p.x.abs() - 0.30).max(lo + 0.045 - p.y).max(p.y - hi + 0.045));
        b.sheet("radiator support", support.hem(0.004, 0.022, |p| p.x.abs() < sy - 0.01), Finish::Black, 1.4, 5.0 * k, &mild());
        b.stage = 8;
        let [m, n] = self.bumpers;
        let (a, z) = (y_in(self.front - 0.08), y_in(self.back - 0.02));
        for (name, foot, m) in [("front bumper bracket ~", a, m), ("rear bumper bracket ~", z, n)] {
            if m[0] == 0.0 { continue; }
            let q = c(m[0], m[1], m[2]);
            b.sheet(name, beam(&[foot, foot.lerp(q, 0.45) + Vec3::Y * 0.004, q], 0.009, 0.026), frame, 4.0, 2.0 * k, &hot);
            b.weld(name, "frame rail ~", 0.05 + rw, 0.02, 14.0);
        }
        self.joints(b);
    }

    fn joints(&self, b: &mut Bench) {
        for (x, y, reach, kn) in [
            ("floor", "sill ~", 0.09, 7.0), ("floor", "bulkhead", 0.06, 7.0), ("floor", "seat wall", 0.05, 7.0), ("floor", "frame rail ~", 0.09, 5.0),
            ("hinge post ~", "sill ~", 0.08, 11.0), ("hinge post ~", "scuttle beam", 0.10, 11.0), ("scuttle beam", "bulkhead", 0.14, 8.0), ("bulkhead", "frame rail ~", 0.12, 8.0),
            ("lock post ~", "sill ~", 0.08, 11.0), ("lock post ~", "deck beam", 0.24, 10.0), ("deck beam", "seat wall", 0.05, 7.0), ("boot floor", "seat wall", 0.06, 7.0), ("boot floor", "frame rail ~", 0.14, 8.0), ("boot floor", "tail crossmember", 0.14, 8.0),
            ("rear wheelhouse ~", "boot floor", 0.16, 6.0), ("inner wing ~", "bulkhead", 0.06, 7.0), ("inner wing ~", "radiator support", 0.09, 7.0), ("inner wing ~", "frame rail ~", 0.20, 5.0), ("front wheelhouse ~", "inner wing ~", 0.08, 5.0), ("radiator support", "frame rail ~", 0.12, 15.0),
        ] {
            b.weld(x, y, reach, 0.045, kn);
        }
    }

    /// The shared vee-eight with its gearbox, its crank `set` behind the front axle and `up` over the road.
    pub fn power(&self, b: &mut Bench, [set, up]: [f32; 2], size: f32, light: f32, skip: &[&str], paint: impl Fn(&str, Finish) -> Finish) {
        let c = |x: f32, y: f32, z: f32| self.c(x, y, z);
        b.stage = 4;
        let crank = c(self.form.axle + set, 0.0, up);
        motor(b, |d| crank + d * size, size * size * size * light, skip, paint);
        self.gears(b, self.form.axle + set + 0.29 * size, up, size);
    }

    /// The gearbox from `g0` back, and what engine and gearbox stand on.
    pub fn gears(&self, b: &mut Bench, g0: f32, up: f32, size: f32) {
        let c = |x: f32, y: f32, z: f32| self.c(x, y, z);
        let g1 = self.wall + 0.46;
        b.lump("gearbox", turned(c(g0, 0.0, up - 0.015), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.165], [0.10, 0.155], [0.19, 0.115], [0.44, 0.095], [0.50, 0.070], [g1 - g0, 0.052], [g1 - g0, 0.0]], 36), Finish::Alloy, 44.0 * size * size, "engine");
        b.bolt("engine block", "front crossmember", c(self.form.axle + 0.03, 0.14, self.rails[0][1] - 0.02), 150.0);
        b.bolt_once("gearbox", "gearbox crossmember", c(self.wall + 0.30, 0.0, up - 0.08), 120.0);
    }

    pub fn bay(&self, b: &mut Bench, half: f32) {
        let c = |x: f32, y: f32, z: f32| self.c(x, y, z);
        let (w, z0) = (self.wall, self.rails[0][1]);
        b.stage = 4;
        let (lo, hi) = (z0 - 0.005, self.brow - 0.040);
        radiator(b, c(self.front + 0.055, 0.0, 0.5 * (lo + hi)), [half, 0.5 * (hi - lo)], 0.0, 12.0);
        let (rt, rb) = (hi - 0.06, lo + 0.07);
        let eng = self.form.axle - 0.10;
        b.rides("radiator hoses", Mesh::tube(&path(&[c(self.front + 0.08, half - 0.07, rt), c(self.front + 0.15, half - 0.11, rt + 0.01), c(eng, 0.10, rt - 0.02)], 0.01), 0.019, 16).with(&Mesh::tube(&path(&[c(self.front + 0.08, 0.07 - half, rb), c(self.front + 0.16, 0.13 - half, rb), c(eng, -0.10, rb + 0.05)], 0.01), 0.021, 16)), Finish::Rubber, 2.0, "radiator");
        servo(b, c(w - 0.004, 0.36, self.cowl - 0.225));
        for y in [0.31, 0.41] {
            b.bolt_once("brake servo", "bulkhead", c(w, y, self.cowl - 0.225), 9.0);
        }
        b.lump("wiper motor", turned(c(w - 0.006, 0.12, self.cowl - 0.10), Vec3::Z, &[[0.0, 0.0], [0.0, 0.036], [0.05, 0.036], [0.055, 0.029], [0.11, 0.029], [0.115, 0.0]], 28), Finish::Black, 1.8, "wiper motor");
        b.bolt_once("wiper motor", "bulkhead", c(w, 0.12, self.cowl - 0.10), 5.0);
        battery(b, c(w - 0.150, -0.40, self.cowl - 0.225), 16.0);
        b.sheet("battery tray", boxed(c(w - 0.115, -0.40, self.cowl - 0.327), [0.105, 0.006, 0.170], 0.004), Finish::Black, 1.5, 0.9, &mild());
        b.weld("battery tray", "bulkhead", 0.07, 0.04, 14.0);
        for x in [0.08, 0.20] {
            b.bolt_once("battery", "battery tray", c(w - x, -0.40, self.cowl - 0.322), 9.0);
        }
        for s in [-1.0f32, 1.0] {
            b.bolt_once("radiator", "radiator support", c(self.front + 0.02, s * half, rt), 16.0);
            b.bolt_once("radiator", "radiator support", c(self.front + 0.02, s * half, rb), 16.0);
        }
    }

    /// Two wishbones and a coil at each front wheel, and the steering gear.
    pub fn front_legs(&self, b: &mut Bench, disc: f32) -> Vec3 {
        let c = |x: f32, y: f32, z: f32| self.c(x, y, z);
        let (ax, hub) = (self.form.axle, self.tyre.hub);
        let y = self.rail_at(ax).x + self.rail[0];
        let to = c(ax, self.track[0] * 0.5, hub);
        b.stage = 3;
        wishbones(b, &Leg { axle: "front", hub: to, inner: y + 0.022, high: hub + 0.165, low: hub - 0.125, span: 0.14, disc, spring: c(ax, y + 0.075, hub + 0.32), kg: 1.0 });
        for s in [-0.14f32, 0.14] {
            b.bolt("front lower wishbone ~", "frame rail ~", c(ax + s, y, hub - 0.060), 24.0);
            b.bolt("front upper wishbone ~", "frame rail ~", c(ax + s * 0.7, y, hub + 0.120), 24.0);
        }
        b.bolt("front upper wishbone ~", "inner wing ~", c(ax, y + 0.04, hub + 0.20), 12.0);
        let (bx, by, bz) = (ax + 0.235, self.rail_at(ax + 0.235).x - self.rail[0] - 0.040, hub + 0.010);
        let knuckle = to + Vec3::new(-0.10, -0.055, -0.115);
        let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
        b.lump("steering box", boxed(c(bx, by, bz + 0.03), [0.036, 0.050, 0.070], 0.016).with(&rod(c(bx, by, bz), c(bx, by, bz - 0.11), 0.015)).with(&rod(c(bx, by, bz - 0.11), c(bx, -by, bz - 0.11), 0.011)).with(&rod(c(bx, by, bz - 0.11), knuckle, 0.009)).with(&rod(c(bx, -by, bz - 0.11), flip(knuckle), 0.009)), Finish::Iron, 11.0, "steering box");
        for x in [-0.04, 0.04] {
            b.bolt_once("steering box", "frame rail left", c(bx + x, by + 0.045, bz + 0.02), 14.0);
        }
        c(bx, by, bz + 0.08)
    }

    /// A live axle on leaves.
    pub fn live_axle(&self, b: &mut Bench, up: f32, brake: f32, kg: f32) {
        let c = |x: f32, y: f32, z: f32| self.c(x, y, z);
        let (rx, hub, g1) = (self.form.rear, self.tyre.hub, self.wall + 0.46);
        b.stage = 3;
        let r = c(rx, 0.0, hub);
        let half = self.track[1] * 0.5;
        b.lump("rear axle", rod(r - Vec3::X * (half - 0.07), r + Vec3::X * (half - 0.07), 0.034).with(&blob(Vec3::new(0.125, 0.120, 0.125)).moved(r)).with(&turned(r + Vec3::Z * 0.09, Vec3::Z, &[[0.0, 0.085], [0.07, 0.058], [0.15, 0.045], [0.16, 0.0]], 28)).with(&boxed(r - Vec3::Z * 0.112, [0.085, 0.085, 0.011], 0.010)), Finish::Black, 52.0 * kg, "rear axle");
        b.inner("propeller shaft", rod(c(g1, 0.0, up - 0.02), c(rx - 0.25, 0.0, hub + 0.005), 0.033), Finish::Under, 7.0, "rear axle");
        let ly = self.rails[2][0] + self.rail[0] + 0.030;
        let long = 0.56;
        let mut leaves = Mesh::default();
        for i in 0..6 {
            let half = long - 0.080 * i as f32;
            let l: Vec<Vec3> = (0..=30).map(|k| { let x = half * (k as f32 / 15.0 - 1.0); c(rx + x, ly, hub - 0.052 - 0.0062 * i as f32 + 0.100 * (x / long).powi(2)) }).collect();
            leaves.add(&Mesh::sweep(&l, &[[-0.022, -0.0028], [0.022, -0.0028], [0.022, 0.0028], [-0.022, 0.0028]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
        }
        for x in [-long, long] {
            leaves.add(&rod(c(rx + x, ly - 0.030, hub + 0.048), c(rx + x, ly + 0.028, hub + 0.048), 0.017));
        }
        b.lump("leaf spring ~", leaves.with(&boxed(c(rx, ly, hub - 0.092), [0.035, 0.007, 0.045], 0.004)), Finish::Iron, 9.0, "rear axle");
        for x in [-long, long] {
            b.bolt("leaf spring ~", "frame rail ~", c(rx + x, ly - 0.03, hub + 0.055), 24.0);
        }
        let (d0, d1) = (r + Vec3::new(ly - 0.09, -0.040, -0.06), r + Vec3::new(ly - 0.12, 0.20, 0.06));
        b.inner("rear damper ~", rod(d0, d0.lerp(d1, 0.6), 0.022).with(&rod(d0, d1, 0.008)), Finish::Black, 1.6, "rear axle");
        self.drums(b, brake);
    }

    fn drums(&self, b: &mut Bench, r: f32) {
        let o = self.c(self.form.rear, self.track[1] * 0.5 - 0.085, self.tyre.hub);
        b.inner("rear brake ~", turned(o, Vec3::X, &[[0.0, 0.0], [0.0, r], [0.012, r + 0.005], [0.060, r + 0.001], [0.065, r - 0.012], [0.067, 0.0]], 64), Finish::Iron, 8.0, "rear axle");
    }

    /// Wheels on trailing arms, driven by open shafts from a casing in the frame, on one leaf
    /// spring that lies across the car.
    pub fn free_axle(&self, b: &mut Bench, up: f32, brake: f32) {
        let c = |x: f32, y: f32, z: f32| self.c(x, y, z);
        let (rx, hub, g1) = (self.form.rear, self.tyre.hub, self.wall + 0.46);
        let half = self.track[1] * 0.5;
        b.stage = 3;
        let r = c(rx, 0.0, hub + 0.012);
        b.lump("differential", blob(Vec3::new(0.115, 0.120, 0.140)).moved(r).with(&turned(r + Vec3::Z * 0.09, Vec3::Z, &[[0.0, 0.085], [0.07, 0.056], [0.15, 0.045], [0.16, 0.0]], 28)).with(&boxed(r - Vec3::Z * 0.120, [0.100, 0.085, 0.016], 0.012)).with(&boxed(r + Vec3::Y * 0.100, [0.110, 0.018, 0.035], 0.008)), Finish::Iron, 38.0, "rear axle");
        b.inner("propeller shaft", rod(c(g1, 0.0, up - 0.02), c(rx - 0.25, 0.0, hub + 0.012), 0.033), Finish::Under, 7.0, "rear axle");
        let (p, q) = (r + Vec3::X * 0.12, c(rx, half - 0.10, hub));
        let joint = |o: Vec3| blob(Vec3::new(0.030, 0.034, 0.034)).moved(o);
        b.inner("drive shaft ~", rod(p, q, 0.026).with(&joint(p)).with(&joint(q)), Finish::Black, 6.0, "rear axle");
        let foot = self.rail_at(rx - 0.47) + Vec3::X * (self.rail[0] + 0.020);
        let foot = Vec3::new(foot.x.min(half - 0.09), hub - 0.02, foot.z);
        b.lump("trailing arm ~", beam(&[foot, c(rx - 0.22, half - 0.105, hub - 0.015), c(rx + 0.09, half - 0.095, hub - 0.02)], 0.014, 0.040).with(&rod(q, q + Vec3::X * 0.13, 0.034)), Finish::Black, 9.0, "rear axle");
        b.bolt("trailing arm ~", "frame rail ~", foot, 24.0);
        let mut leaves = Mesh::default();
        for i in 0..9 {
            let w = half - 0.10 - 0.055 * i as f32;
            let l: Vec<Vec3> = (0..=30).map(|k| { let y = w * (k as f32 / 15.0 - 1.0); c(rx + 0.185, y, hub - 0.035 - 0.0062 * i as f32 - 0.075 * (y / half).powi(2)) }).collect();
            leaves.add(&Mesh::sweep(&l, &[[-0.028, -0.0028], [0.028, -0.0028], [0.028, 0.0028], [-0.028, 0.0028]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
        }
        b.lump("leaf spring", leaves, Finish::Iron, 17.0, "rear axle");
        for y in [0.07, 0.11] {
            b.bolt("differential", "rear crossmember", c(rx + 0.01, y, hub + 0.12), 26.0);
        }
        let d0 = c(rx + 0.09, half - 0.12, hub - 0.05);
        let d1 = c(rx + 0.05, self.rails[2][0] - 0.02, hub + 0.23);
        b.inner("rear damper ~", rod(d0, d0.lerp(d1, 0.6), 0.022).with(&rod(d0, d1, 0.008)), Finish::Black, 1.6, "rear axle");
        self.drums(b, brake);
    }

    /// Two pipes from the engine to the tail: `run` is how far from the middle they lie under the
    /// floor, `out` where they end.
    pub fn exhausts(&self, b: &mut Bench, [set, up]: [f32; 2], run: f32, out: [f32; 3]) {
        let c = |x: f32, y: f32, z: f32| self.c(x, y, z);
        let (ax, rx, w, hub) = (self.form.axle, self.form.rear, self.wall, self.tyre.hub);
        let under = self.floor - 0.055;
        b.stage = 3;
        for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
            let lump = format!("exhaust {n}");
            let y = run * s;
            b.lump(&format!("exhaust pipe {n}"), Mesh::tube(&path(&[c(ax + set + 0.30, 0.22 * s, up - 0.04), c(w - 0.04, 0.23 * s, under + 0.02), c(w + 0.26, y, under), c(w + 0.55, y, under), c(rx - 1.0, y, under), c(rx - 0.70, y, under), c(rx - 0.32, y * 0.95, under + 0.03), c(rx - 0.10, y * 0.95, hub + 0.13), c(rx + 0.14, y, hub + 0.13), c(rx + 0.36, y, self.boot - 0.085)], 0.012), 0.025, 18), Finish::Steel, 6.0, &lump);
            let (a, z) = (c(rx + 0.36, y, self.boot - 0.085), c(self.back + 0.02, out[1] * s, self.boot - 0.095));
            b.lump(&format!("silencer {n}"), silencer(a, z, 0.070, 0.045), Finish::Steel, 6.0, &lump);
            b.lump(&format!("exhaust tip {n}"), tip(&[a.lerp(z, 0.9), z.lerp(c(out[0], out[1] * s, out[2]), 0.5), c(out[0], out[1] * s, out[2])], 0.027), Finish::Chrome, 0.7, &lump);
            b.bolt_once(&format!("silencer {n}"), "boot floor", c(rx + 0.45, y, self.boot - 0.03), 3.0);
            b.bolt_once(&format!("exhaust pipe {n}"), "floor", c(w + 0.60, y, self.floor - 0.02), 3.0);
        }
    }

    pub fn tank(&self, b: &mut Bench, mid: Vec3, half: [f32; 3], filler: Vec3, kg: f32, on: &str) {
        b.stage = 3;
        b.lump("fuel tank", boxed(mid, half, 0.03).with(&Mesh::tube(&path(&[mid + Vec3::Y * half[1] * 0.8, mid.lerp(filler, 0.5) + Vec3::Z * 0.02, filler], 0.015), 0.024, 16)), Finish::Black, kg, "fuel tank");
        for s in [-0.6, 0.6] {
            b.bolt("fuel tank", on, mid + Vec3::new(half[0] * 0.6, half[1], half[2] * s), 32.0);
        }
    }
}

/// How the skin is cut into panels: every zone is asked with x behind the nose, the distance from
/// the middle and the height, and is negative inside.
pub(crate) struct Coat {
    pub on: Spider,
    pub cell: f32,
    pub wide: f32,
    pub high: f32,
    pub arch: Zone,
    pub low: fn(f32) -> f32,
    pub nose: Zone,
    pub hood: Zone,
    pub scuttle: Zone,
    pub cockpit: Zone,
    pub door: Zone,
    pub boot: Zone,
    /// What is left of the back between the wings.
    pub deck: Zone,
    pub tail: Zone,
    pub cloth: (fn() -> Matter, f32),
    pub kg: f32,
    /// How far the door's casing stands in from its plain place, toward the people.
    pub casing: Zone,
    /// The panels round the lids are welded and filled, so that no gap shows between them.
    pub flush: bool,
    /// Glass that winds down into the doors.
    pub winds: bool,
}

pub(crate) struct Skins {
    /// The left half of everything, with the arches and the cockpit cut out.
    pub all: Mesh,
    pub nose: Mesh,
    pub tail: Mesh,
}

impl Coat {
    /// One of the panels round the lids. A flush one runs on under its neighbour.
    pub fn panel(&self, all: &Mesh, z: Zone) -> Mesh {
        let r = |p: Vec3| self.on.form.r(p);
        if !self.flush { return all.keep(|p| z(r(p)) + GAP); }
        let lids = |q: Vec3| [self.hood, self.boot, self.door].iter().map(|z| z(q)).fold(f32::MAX, f32::min);
        all.keep(|p| z(r(p)) - 2.5 * GAP).drop(|p| lids(r(p)) - GAP)
    }

    pub fn dress(&self, b: &mut Bench) -> Skins {
        let s = &self.on;
        let f = s.form;
        let r = |p: Vec3| f.r(p);
        let (cloth, mm) = self.cloth;
        let (cloth, k) = (cloth(), self.kg);
        let lowest = (0..50).map(|i| (self.low)(0.1 * i as f32) - 0.03).fold(0.16, f32::min);
        let all = f.half(self.cell, lowest, self.high, self.wide).drop(|p| (self.arch)(r(p))).drop(|p| (self.cockpit)(r(p))).keep(|p| { let q = r(p); (self.low)(q.x) - q.z });
        let zone = |z: Zone| all.keep(|p| z(r(p)) + GAP);
        let lids = |q: Vec3| [self.nose, self.tail, self.hood, self.scuttle, self.door, self.boot, self.deck].iter().map(|z| z(q)).fold(f32::MAX, f32::min);
        let rest = all.drop(|p| lids(r(p)) - GAP);
        let mid = 0.5 * (s.hinge + s.post);
        b.stage = 7;
        b.sheet("front wing ~", fold(rest.keep(|p| r(p).x - mid), 0.002, 0.014), Finish::Paint, mm, 11.0 * k, &cloth);
        let hem = |m: Mesh| if self.flush { m } else { fold(m, 0.002, 0.012) };
        let scuttle = self.panel(&all, self.scuttle);
        if !scuttle.tris.is_empty() {
            b.sheet("scuttle panel", hem(scuttle).both(), Finish::Paint, mm, 3.0 * k, &cloth);
        }
        b.stage = 5;
        b.sheet("rear wing ~", fold(rest.keep(|p| mid - r(p).x), 0.002, 0.014), Finish::Paint, mm, 14.0 * k, &cloth);
        let deck = self.panel(&all, self.deck);
        if !deck.tris.is_empty() {
            b.sheet("deck panel", hem(deck).both(), Finish::Paint, mm, 5.0 * k, &cloth);
            b.weld("deck panel", "rear wing ~", 0.04, 0.05, 6.0);
        }
        b.stage = 9;
        let under = |p: Vec3| if (f.skin)(r(p)) > -0.007 { let q = f.tuck(p, 0.010); Vec3::new(p.x, q.y, q.z) } else { p };
        for (n, z, kg, cross) in [("hood", self.hood, 14.0f32, 0.62f32), ("boot lid", self.boot, 9.0, 0.5)] {
            let m = zone(z);
            if m.tris.is_empty() { continue; }
            let (x0, x1) = span(&f, &m);
            let xm = x0 + (x1 - x0) * cross;
            let ribs = |q: Vec3| (-(z(q) + 0.070)).min(((q.y - 0.10 - 0.36 * ((q.x - xm) / (x1 - x0)).abs()).abs() - 0.028).min((q.x - xm).abs() - 0.030));
            b.sheet(&format!("{n} frame"), m.clone().offset(-0.016).keep(|p| { let q = r(p); ribs(q).max(z(q) + 0.012) }).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).map(under).both(), Finish::Paint, mm, kg * 0.40 * k, &cloth);
            b.sheet(n, fold(m, 0.002, 0.014).both(), Finish::Paint, mm, kg * k, &cloth);
            b.weld(&format!("{n} frame"), n, 0.03, 0.045, 4.0);
        }

        // the door: skin, casing, a beam between hinges and latch
        b.stage = 6;
        let leaf = zone(self.door);
        let (x0, x1) = span(&f, &leaf);
        b.sheet("door ~", fold(leaf.clone(), 0.002, 0.024), Finish::Paint, mm, 11.0 * k, &cloth);
        let casing = leaf.clone().offset(-0.050).keep(|p| { let q = r(p); ((self.door)(q) + 0.024).max(0.030 - (self.cockpit)(q)) }).map(|p| p - Vec3::X * (self.casing)(r(p)));
        b.sheet("door casing ~", casing.hem(0.004, 0.012, |_| true), Finish::Leather, 2.0, 3.0, &crate::tailor::plastic());
        let run = |z: f32, d: f32| (0..=8).map(|i| f.side(x0 + 0.05 + (x1 - x0 - 0.09) * i as f32 / 8.0, z, -d)).collect::<Vec<_>>();
        b.sheet("door beam ~", beam(&run(s.floor + 0.30, 0.036), 0.011, 0.045), Finish::Under, 1.5, 5.0, &hot());
        // a padded rail closes the casing's upper edge, and the glass is wound down behind it
        let top = |x: f32| (0..160).map(|i| s.belt + 0.10 - 0.002 * i as f32).find(|z| { let q = r(f.side(x, *z, 0.0)); (self.door)(q) < 0.0 && (self.cockpit)(q) > 0.0 && (f.skin)(q).abs() < 0.004 }).unwrap_or(s.belt - 0.05);
        let rail = path(&(0..=10).map(|i| { let x = x0 + 0.045 + (x1 - x0 - 0.085) * i as f32 / 10.0; f.side(x, top(x) - 0.020, -0.050) }).collect::<Vec<_>>(), 0.012);
        b.rides("door rail ~", bead(&rail, 0.021, 0.026, false), Finish::Leather, 0.6, "door casing ~");
        if self.winds {
        b.rides("door glass ~", Mesh::grid(16, 40, |a, t| { let x = x0 + 0.10 + (x1 - x0 - 0.17) * t; f.side(x, s.belt - 0.085 - 0.30 * a, -0.030) }), Finish::Glass, 5.0, "door ~");
        b.rides("window lift ~", rod(f.side(x0 + 0.20, s.belt - 0.40, -0.036), f.side(x1 - 0.25, s.belt - 0.16, -0.036), 0.007).with(&rod(f.side(x1 - 0.25, s.belt - 0.40, -0.036), f.side(x0 + 0.20, s.belt - 0.16, -0.036), 0.007)), Finish::Steel, 3.5, "door ~");
        }
        b.weld("door casing ~", "door ~", 0.075, 0.045, 2.5);
        b.weld("door beam ~", "door ~", 0.07, 0.045, 8.0);
        let zs = [s.floor + 0.14, s.belt - 0.20];
        for z in zs {
            b.bolt("door ~", "hinge post ~", f.side(s.hinge + 0.03, z, -0.02), 20.0);
        }
        b.bolt("door beam ~", "hinge post ~", f.side(s.hinge + 0.03, s.floor + 0.30, -0.036), 18.0);
        b.bolt("door beam ~", "lock post ~", f.side(s.post + 0.02, s.floor + 0.30, -0.036), 13.0);
        b.bolt("door ~", "lock post ~", f.side(s.post + 0.01, s.belt - 0.22, -0.02), 11.0);

        for (x, y, reach, kn) in [
            ("front wing ~", "inner wing ~", 0.09, 8.0), ("front wing ~", "hinge post ~", 0.11, 8.0), ("front wing ~", "scuttle beam", 0.12, 7.0), ("front wing ~", "sill ~", 0.10, 6.0), ("front wing ~", "front wheelhouse ~", 0.06, 5.0),
            ("rear wing ~", "lock post ~", 0.11, 8.0), ("rear wing ~", "sill ~", 0.10, 6.0), ("rear wing ~", "rear wheelhouse ~", 0.06, 6.0), ("rear wing ~", "deck beam", 0.14, 7.0),
        ] {
            b.weld(x, y, reach, 0.05, kn);
        }
        if b.parts.iter().any(|p| p.name == "scuttle panel") {
            b.weld("scuttle panel", "scuttle beam", 0.10, 0.05, 6.0);
            b.weld("scuttle panel", "front wing ~", 0.04, 0.05, 6.0);
        }
        Skins { nose: self.panel(&all, self.nose), tail: self.panel(&all, self.tail), all }
    }
}

/// First and last x of a sheet.
pub(crate) fn span(f: &Form, m: &Mesh) -> (f32, f32) {
    m.points.iter().fold((f32::MAX, f32::MIN), |(a, b), p| { let x = f.r(*p).x; (a.min(x), b.max(x)) })
}

/// A screen that stands free: its foot and its head as places on the left half, from the middle
/// outward, and how it is framed.
pub(crate) struct Screen<'a> {
    pub foot: &'a [Vec3],
    pub head: &'a [Vec3],
    /// How far the glass swells forward between foot and head.
    pub swell: f32,
    /// Half thickness of the frame below, above and at the sides.
    pub bars: [f32; 3],
    pub frame: Finish,
    /// Where the posts end inside the body, on the left; straight down if not given.
    pub leg: Option<Vec3>,
}

impl Screen<'_> {
    /// A place on the glass: `t` from -1 (right) to 1 (left), `h` from foot to head.
    pub fn at(&self, t: f32, h: f32) -> Vec3 {
        let line = |k: &[Vec3]| { let l = Curve::new(&k.iter().map(|p| p.to_array()).collect::<Vec<_>>()); Vec3::from(l.at(l.len() * t.abs())) };
        let p = line(self.foot).lerp(line(self.head), h) + Vec3::new(0.0, 0.5, 1.0) * (self.swell * (h * PI).sin());
        Vec3::new(p.x * if t < 0.0 { -1.0 } else { 1.0 }, p.y, p.z)
    }

    pub fn fit(&self, b: &mut Bench, on: &str, kg: f32) {
        b.stage = 6;
        b.sheet("windscreen", Mesh::grid(26, 90, |s, t| self.at((2.0 * t - 1.0) * 0.994, 0.012 + 0.976 * s)).flipped(), Finish::Glass, 5.6, kg, &laminated());
        let n = 60;
        let run = |h: f32| (0..=n).map(|i| self.at(2.0 * i as f32 / n as f32 - 1.0, h)).collect::<Vec<_>>();
        let side: Vec<Vec3> = (0..=20).map(|i| self.at(1.0, i as f32 / 20.0)).collect();
        let [lo, hi, at_side] = self.bars;
        let bar = |l: &[Vec3], a: f32| Mesh::sweep(l, &ellipse(a * 0.9, a, 14), true, false, |_| Vec3::Y, |_| 1.0);
        b.sheet("screen header", bar(&run(1.0), hi), self.frame, 1.8, 2.2, &hot());
        b.sheet("screen sill", bar(&run(0.0), lo), self.frame, 1.5, 1.6, &hot());
        // the post goes on down into the body
        let d = (side[0] - side[4]).normalize();
        let mut post = match self.leg { Some(p) => vec![p, side[0].lerp(p, 0.45) - Vec3::Y * 0.012], None => vec![side[0] + d * 0.16 - Vec3::X * 0.004, side[0] + d * 0.06] };
        post.extend(side.iter().step_by(4));
        b.sheet("screen pillar ~", Mesh::sweep(&path(&post, 0.02), &ellipse(at_side, at_side * 1.35, 16), true, false, |_| Vec3::X, |_| 1.0), self.frame, 2.4, 2.6, &hot());
        for (x, y, reach, kn) in [("screen pillar ~", "screen header", 0.05, 12.0), ("screen pillar ~", "screen sill", 0.05, 9.0), ("screen pillar ~", "hinge post ~", 0.16, 14.0), ("screen pillar ~", "scuttle beam", 0.14, 14.0), ("screen sill", on, 0.05, 6.0), ("windscreen", "screen header", 0.04, 2.5), ("windscreen", "screen sill", 0.04, 2.5), ("windscreen", "screen pillar ~", 0.05, 2.5)] {
            b.weld(x, y, reach, 0.04, kn);
        }
        b.rides("screen seal", bead(&{ let mut l: Vec<Vec3> = run(0.03).iter().map(|p| *p + Vec3::Z * 0.003).collect(); l.extend(run(0.97).iter().rev().map(|p| *p + Vec3::Z * 0.003)); l }, 0.004, 0.004, true), Finish::Rubber, 0.3, "windscreen");
    }
}

/// A round lamp of seven inches standing upright in a rim of its own: bowl, bulb, fluted glass, and
/// a painted shell reaching `deep` back into the wing.
pub(crate) fn headlamp(b: &mut Bench, p: Vec3, d: Vec3, deep: f32, on: &str) {
    b.rides("headlamp shell ~", turned(p, d, &[[-deep, 0.093], [-0.040, 0.1000], [-0.006, 0.1010], [0.002, 0.0990]], 90), Finish::Paint, 0.5, on);
    b.rides("headlamp bowl ~", turned(p - d * 0.075, d, &[[0.0, 0.0], [0.004, 0.030], [0.030, 0.064], [0.070, 0.086], [0.078, 0.088]], 72).flipped(), Finish::Mirror, 0.8, on);
    b.rides("headlamp bulb ~", turned(p - d * 0.060, d, &[[0.0, 0.010], [0.030, 0.012], [0.042, 0.008], [0.045, 0.0]], 24), Finish::White, 0.1, on);
    let glass = Mesh::grid(50, 120, |s, t| {
        let (sn, cs) = (t * TAU).sin_cos();
        let q = 0.0865 * s;
        // upright flutes in the glass
        let flute = 0.0007 * (q * cs * TAU / 0.0085).sin() * ease(0.0865, 0.078, q);
        Vec3::new(0.024 - 2.6 * q * q + flute, q * cs, q * sn)
    }).turned(Quat::from_rotation_z(PI * 0.5)).turned(Quat::from_rotation_arc(Vec3::Y, d)).moved(p);
    b.rides("headlamp lens ~", glass, Finish::LampGlass, 0.5, on);
    b.rides("headlamp ring ~", turned(p, d, &[[-0.012, 0.1015], [0.004, 0.1010], [0.012, 0.0970], [0.015, 0.0915], [0.010, 0.0870], [0.002, 0.0860]], 90), Finish::Chrome, 0.3, on);
}

/// Four wire wheels with eared nuts, and a fifth lying in the boot.
pub(crate) fn wired(b: &mut Bench, s: &Spider, spare: Vec3) {
    b.stage = 6;
    let (rim, wires, nut) = wire_wheel();
    let (f, tyre) = (s.form, s.tyre);
    for (axle, group, x, track) in [("front", "front ~ corner", f.axle, s.track[0]), ("rear", "rear axle", f.rear, s.track[1])] {
        shoe(b, axle, group, f.c(x, track * 0.5, tyre.hub), tyre, (rim.clone(), Finish::Silver), vec![("wires", wires.clone(), Finish::Brushed), ("spinner", nut.clone(), Finish::Chrome)], [9.0, 7.5]);
    }
    b.lump("spare wheel", Tyre { hub: tyre.r - 0.005, ..tyre }.mesh().with(&rim).with(&wires).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.92, p.y * 0.85, p.z * 0.92)).moved(spare), Finish::Rubber, 13.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", spare + Vec3::new(0.18, -0.07, 0.0), 7.0);
}

/// Carpet on floor, toe board and seat wall, plates on the sills, panels ahead of the doors, and the
/// loom behind the dash.
pub(crate) fn lining(b: &mut Bench, s: &Spider) {
    let fl = s.floor;
    let c = |x: f32, y: f32, z: f32| s.c(x, y, z);
    let w = s.wall;
    let half = s.edge(w + 0.10, fl + 0.25, 0.150).x;
    b.rides("carpet", Mesh::grid(60, 80, |a, t| { let x = w + 0.030 + (s.seat - w - 0.060) * a; let y = (s.edge(x.max(w + 0.18), fl + 0.06, 0.110).x) * (2.0 * t - 1.0); c(x, y, s.floor_at(x, y) + 0.014) }), Finish::Carpet, 5.0, "floor");
    b.rides("toe board", Mesh::grid(20, 60, |a, t| { let y = half * (2.0 * t - 1.0); c(w + 0.030 - 0.012 * a, y, s.floor_at(w + 0.03, y) + 0.014 + 0.30 * a) }), Finish::Carpet, 1.5, "bulkhead");
    let up = s.belt - fl - 0.095;
    b.rides("rear carpet", Mesh::grid(30, 60, |a, t| { let z = fl + 0.02 + up * a; let y = (half + 0.01) * (2.0 * t - 1.0); c(s.seat - 0.015 + 0.080 * a, y, z.max(s.floor_at(s.seat - 0.01, y) + 0.01)) }), Finish::Carpet, 2.0, "seat wall");
    let (d0, d1) = (s.hinge + 0.060, s.post - 0.015);
    b.rides("sill plate ~", Mesh::grid(50, 8, |a, t| { let x = d0 + (d1 - d0) * a; let y = s.edge(x, fl + 0.12, 0.030).x; c(x, y - 0.085 * (1.0 - t), fl + 0.118 + 0.0015 * (t * 40.0).sin()) }).flipped(), Finish::Brushed, 0.5, "sill ~");
    b.rides("kick panel ~", Mesh::grid(20, 24, |a, t| s.edge(w + 0.040 + (s.hinge - w - 0.080) * a, fl + 0.05 + 0.40 * t, 0.115)).flipped(), Finish::Leather, 0.7, "hinge post ~");
    let z = s.cowl - 0.160;
    b.rides("wiring loom", bead(&path(&[c(w + 0.060, 0.08 - half, z), c(w + 0.060, 0.0, z + 0.02), c(w + 0.060, half - 0.08, z)], 0.02), 0.010, 0.010, false), Finish::Black, 4.0, "scuttle beam");
}

/// A bright tube, rounded off at both ends.
pub(crate) fn horn(l: &[Vec3], half: [f32; 2]) -> Mesh {
    Mesh::sweep(&path(l, 0.008), &ellipse(half[0], half[1], 28), true, false, |_| Vec3::X, |t| { let e = (t.min(1.0 - t) / 0.085).min(1.0); (1.0 - (1.0 - e).powi(2)).max(0.01).sqrt() })
}

/// The upholstered back of a seat from `tailor::bucket`, seen by whoever stands behind an open car.
pub(crate) fn seat_back(b: &mut Bench, s: &Bucket) {
    let k = s.tall / 0.55;
    let (foot, head) = (Vec2::new(0.455 + s.lean * 0.10, 0.06 * k), Vec2::new(0.455 + s.lean * 1.14, 0.545 * k));
    let (mid, up) = ((foot + head) * 0.5, (head - foot).normalize());
    let (tall, out) = ((head - foot).length() * 0.5, Vec2::new(up.y, -up.x));
    let e = |v: f32, n: f32| v.signum() * v.abs().powf(n);
    let back = Mesh::grid(60, 96, |a, t| {
        let (sa, ca) = ((a * PI).sin().max(0.0), (a * PI).cos());
        let (p, q) = (t * TAU).sin_cos();
        let (across, high) = (e(q, 0.42) * sa.powf(0.30), e(ca, 0.45));
        let u = mid + out * (0.052 + 0.044 * e(p, 0.8) * sa.powf(0.5) * (1.0 - 0.25 * across * across)) + up * tall * high;
        s.front + Vec3::new(s.wide * (0.965 - 0.05 * high) * across, u.y, -u.x)
    });
    b.inner("seat back ~", back, Finish::Leather, 2.5, "seat ~");
    b.parts.iter_mut().filter(|p| p.name.starts_with("seat shell")).for_each(|p| p.finish = Finish::Leather);
}

/// A small separate cushion and a back that comes round the shoulders, each with a sunk panel of
/// long pleats inside a line of piping. `s.hug` is how far the back comes round.
pub(crate) fn tub(b: &mut Bench, s: &Bucket, floor: f32, piping: Finish) {
    // an upholstered slab on an outline: `q` across and `v` along run from -1 to 1
    let slab = |half: Vec2, n: f32, panel: Vec2, fat: [f32; 2], place: &dyn Fn(f32, f32, f32) -> Vec3| {
        let sheet = |face: bool| Mesh::grid(84, 220, |a, t| {
            let (r, (sn, cs)) = ((a * PI * 0.5).sin(), (t * TAU).sin_cos());
            let o = r * (cs.abs().powf(n) + sn.abs().powf(n)).powf(-1.0 / n);
            let (q, v) = (cs * o, sn * o);
            let round = (1.0 - r.powf(5.0)).max(0.0).sqrt();
            if !face { return place(q, v, -fat[1] * round); }
            let e = Vec2::new((q * half.x).abs() - panel.x + 0.05, (v * half.y).abs() - panel.y + 0.05);
            let d = e.max(Vec2::ZERO).length() + e.max_element().min(0.0) - 0.05;
            let sunk = 0.007 * ease(0.022, 0.0, d);
            let pleat = 0.0052 * (q * half.x * PI / 0.044).cos().abs().sqrt() * ease(-0.004, -0.020, d);
            place(q, v, fat[0] * round - sunk + pleat)
        });
        let l: Vec<Vec3> = ring(&[[-panel.x, -panel.y], [panel.x, -panel.y], [panel.x, panel.y], [-panel.x, panel.y]], 0.05, 0.010).iter().map(|p| {
            let (q, v) = (p.x / half.x, p.y / half.y);
            let r: f32 = (q.abs().powf(n) + v.abs().powf(n)).powf(1.0 / n);
            place(q, v, fat[0] * (1.0 - r.powf(5.0)).max(0.0).sqrt() - 0.0045)
        }).collect();
        (sheet(true).with(&sheet(false).flipped()), bead(&l, 0.0030, 0.0030, true))
    };
    let deep = 0.245f32;
    let (seat, line) = slab(Vec2::new(s.wide, deep), 4.2, Vec2::new(s.wide * 0.60, deep * 0.66), [0.044, 0.070], &|q, v, t| {
        let x = deep * (1.0 - v);
        s.front + Vec3::new(s.wide * q * (1.0 - 0.05 * v), t - 0.030 - 0.075 * x + 0.020 * q.abs().powi(3), -x)
    });
    let k = s.tall / 0.55;
    let (foot, head) = (Vec2::new(0.470 + s.lean * 0.05, 0.010), Vec2::new(0.470 + s.lean * 1.05, 0.565 * k));
    let (mid, up) = ((foot + head) * 0.5, (head - foot).normalize());
    let (tall, out) = ((head - foot).length() * 0.5, Vec2::new(up.y, -up.x));
    let (back, over) = slab(Vec2::new(s.wide, tall), 3.0, Vec2::new(s.wide * 0.56, tall * 0.60), [0.040, 0.034], &|q, v, t| {
        let u = mid + up * tall * v - out * (t + s.hug * q.abs().powf(2.6) - 0.012 * (1.0 - v * v));
        s.front + Vec3::new(s.wide * q * (1.0 - 0.07 * v), u.y, -u.x)
    });
    b.lump("seat ~", seat.with(&back), Finish::Leather, s.kg * 0.6, "seat ~");
    b.inner("seat piping ~", line.with(&over), piping, 0.1, "seat ~");
    let (top, low) = (s.front.y - 0.090, floor + 0.004);
    b.lump("seat shell ~", boxed(Vec3::new(s.front.x, 0.5 * (top + low), s.front.z - deep), [s.wide * 0.88, 0.5 * (top - low), deep * 0.86], 0.02), Finish::Black, s.kg * 0.4, "seat ~");
    let run = |y: f32| boxed(Vec3::new(s.front.x + y, floor + 0.012, s.front.z - 0.23), [0.013, 0.010, 0.25], 0.004);
    b.inner("seat runner ~", run(s.wide * 0.72).with(&run(-s.wide * 0.72)), Finish::Steel, 1.5, "seat ~");
}

/// A slim curved blade from corner to corner; `l` are its places on the left half, (x, y), from the
/// corner inward.
pub(crate) fn blade(b: &mut Bench, f: &Form, name: &str, l: &[[f32; 2]], z: f32, skin: &str) {
    let mut line: Vec<Vec3> = l.iter().map(|p| f.c(p[0], p[1], z)).collect();
    line.extend(l.iter().rev().skip(1).map(|p| f.c(p[0], -p[1], z)));
    let line = path(&line, 0.012);
    let section: Vec<Vec2> = (0..28).map(|i| { let (s, k) = (i as f32 / 28.0 * TAU).sin_cos(); Vec2::new(0.019 * s.signum() * s.abs().powf(0.9), 0.041 * k.signum() * k.abs().powf(0.9)) }).collect();
    let end = |t: f32| { let e = (t.min(1.0 - t) / 0.035).min(1.0); 0.55 + 0.45 * (1.0 - (1.0 - e).powi(2)).max(0.0).sqrt() };
    let m = Mesh::sweep(&line, &section, true, false, |_| Vec3::Y, end);
    b.sheet(name, m, Finish::Chrome, 2.2, 7.0, &hot());
    b.weld(name, &format!("{name} bracket ~"), 0.07, 0.03, 14.0);
    b.weld(name, skin, 0.10, 0.08, 3.0);
}

/// The roof folded away under a buttoned cover on the deck panel, from `x0` to `x1`, `high` at its
/// fullest.
pub(crate) fn roof_bag(b: &mut Bench, f: &Form, [x0, x1]: [f32; 2], half: f32, high: f32) {
    let long = x1 - x0;
    let lie = |x: f32, y: f32| {
        let (u, v) = (((x - x0) / long).clamp(0.0, 1.0), (y.abs() / half).min(1.0));
        let swell = (1.0 - (1.0 - u).powi(4)) * (1.0 - u.powi(5)) * (1.0 - v.powi(8)).max(0.0).sqrt();
        f.top(x.max(x0 + 0.005), y.abs(), 0.0).y + 0.004 + (high + 0.005 * (y * 23.0 + 4.0 * u).sin() + 0.003 * (y * 61.0 - 9.0 * u).sin()) * swell
    };
    let edge = |w: f32| 0.020 * w.powi(6);
    let cover = Mesh::grid(64, 160, |s, t| {
        let (y, w) = (half * (2.0 * t - 1.0), 2.0 * t - 1.0);
        let lap = 0.10;
        let x = x0 + (long - 0.005) * ((s - lap) / (1.0 - lap)).max(0.0) - edge(w);
        Vec3::new(y, lie(x, y) - 0.070 * ((lap - s) / lap).max(0.0), f.axle - x)
    });
    b.rides("roof cover", cover.both(), Finish::Cloth, 14.0, "deck panel");
    let studs = (0..9).fold(Mesh::default(), |m, i| {
        let y = half * 0.2375 * (i as f32 - 4.0);
        let x = x1 - 0.016 - edge(y / half);
        m.with(&turned(Vec3::new(y, lie(x, y), f.axle - x), Vec3::Y, &[[0.0, 0.0085], [0.003, 0.0075], [0.0045, 0.0]], 20))
    });
    b.rides("roof cover studs", studs, Finish::Chrome, 0.1, "deck panel");
}

/// The roof folded away under its lid: three bows and the cloth rolled round them.
pub(crate) fn folded_roof(b: &mut Bench, s: &Spider, x: f32, half: f32, kg: f32) {
    let z = s.belt - 0.150;
    let roll = |dx: f32, dz: f32, r: f32| bead(&path(&[s.c(x + dx - 0.05, -half, z + dz - 0.03), s.c(x + dx, -half * 0.8, z + dz), s.c(x + dx + 0.01, 0.0, z + dz + 0.012), s.c(x + dx, half * 0.8, z + dz), s.c(x + dx - 0.05, half, z + dz - 0.03)], 0.02), r, r * 0.8, false);
    b.lump("folded roof", roll(0.0, 0.0, 0.050).with(&roll(0.085, -0.004, 0.046)).with(&roll(0.045, -0.060, 0.050)), Finish::Rubber, kg, "folded roof");
    b.bolt("folded roof", "deck beam", s.c(s.seat + 0.12, half * 0.8, s.belt - 0.075), 9.0);
}

/// Rows of cuts through a wheel or a guard, told by the way round: 0 in the middle of a rib, 1 between two.
pub(crate) fn teeth(a: f32, n: f32) -> f32 { ((a / TAU * n).rem_euclid(1.0) - 0.5).abs() * 2.0 }
