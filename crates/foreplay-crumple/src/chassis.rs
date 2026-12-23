// SPDX-License-Identifier: MPL-2.0
//! What low fast cars stand on: the welded shell of a hardtop with its engine in front and a live
//! axle behind, and the tub of a two-seater with its engine behind the people.

use crate::kit::{Bench, Finish, Tyre, blob, boxed, ellipse, rod, turned};
use crate::shape::{Mesh, ease, path};
use crate::tailor::{Form, Leg, battery, hot, mild, motor, radiator, servo, silencer, tip, wishbones};
use crate::vehicle::Matter;
use crate::works::beam;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Straight pieces between landmarks: x of a drawing to x of this car.
fn along(from: &[f32], to: &[f32], x: f32) -> f32 {
    let i = from.partition_point(|k| *k <= x).clamp(1, from.len() - 1);
    to[i - 1] + (to[i] - to[i - 1]) * (x - from[i - 1]) / (from[i] - from[i - 1])
}

/// A tub for two with the engine behind. Everything is `x` behind the nose, `z` above the road.
pub(crate) struct Mid {
    pub form: Form,
    /// Foot of the bulkhead ahead of the people, and of the one behind them.
    pub fore: f32,
    pub aft: f32,
    pub floor: f32,
    /// Top of the beam under the screen, and of the wall behind the seats.
    pub cowl: [f32; 2],
    pub belt: f32,
    /// The hoop over the seats: x, and height of its middle.
    pub hoop: [f32; 2],
    /// Screen pillar from foot to top.
    pub pillar: [[f32; 3]; 3],
    /// Distance of the long rails from the middle, ahead and behind.
    pub rails: [f32; 2],
    /// Nose and tail ends of the rails.
    pub ends: [f32; 2],
    /// How far the beams stand under the skin.
    pub deep: f32,
    pub bone: Matter,
    pub shell: Matter,
    /// Thickness of the floor and walls, millimetres, and the weight of the lot against a steel one.
    pub mm: f32,
    pub kg: f32,
    pub look: Finish,
    /// How fat the beams are against thin tube.
    pub fat: f32,
    /// Half the width of the tunnel.
    pub tunnel: f32,
    pub arch: [f32; 2],
}

impl Mid {
    /// From the drawing all of these share to this car.
    fn x(&self, x: f32) -> f32 {
        let f = &self.form;
        along(&[0.0, 0.130, 0.980, 1.355, 2.660, 3.320, 4.050, 4.2], &[self.ends[0] - 0.13, self.ends[0], f.axle, self.fore, self.aft, f.rear, self.ends[1], self.ends[1] + 0.15], x)
    }
    fn z(&self, z: f32) -> f32 {
        self.floor + if z < 0.30 { z - 0.196 } else { 0.104 + (z - 0.30) * (self.belt - self.floor - 0.104) / 0.42 }
    }

    pub fn build(&self, b: &mut Bench) {
        let (f, w) = (self.form, self.fat);
        let [fy, ry] = self.rails;
        b.stage = 0;
        let mut put = |n: &str, k: &[[f32; 3]], a: f32, h: f32, mm: f32, kg: f32| {
            let l: Vec<Vec3> = k.iter().map(|p| f.c(self.x(p[0]), p[1], self.z(p[2]))).collect();
            b.sheet(n, beam(&l, a * w, h * w), self.look, mm, kg * self.kg, &self.bone);
        };
        put("front lower rail ~", &[[0.130, fy, 0.265], [0.55, fy, 0.250], [0.80, fy - 0.012, 0.238], [1.350, fy + 0.012, 0.235]], 0.032, 0.038, 2.2, 9.5);
        put("front upper rail ~", &[[0.330, fy, 0.450], [0.80, fy + 0.007, 0.500], [1.350, fy + 0.032, 0.545]], 0.026, 0.030, 1.8, 5.2);
        put("front post ~", &[[0.336, fy, 0.285], [0.346, fy, 0.440]], 0.024, 0.024, 1.6, 0.9);
        put("front brace ~", &[[0.800, fy, 0.262], [0.800, fy + 0.006, 0.480]], 0.020, 0.024, 2.0, 1.2);
        put("front lower crossmember", &[[0.150, -fy + 0.03, 0.262], [0.150, fy - 0.03, 0.262]], 0.020, 0.020, 1.6, 1.6);
        put("front upper crossmember", &[[0.350, -fy + 0.03, 0.450], [0.350, fy - 0.03, 0.450]], 0.020, 0.020, 1.6, 1.6);
        put("front axle crossmember", &[[0.980, -fy + 0.03, 0.236], [0.980, fy - 0.03, 0.236]], 0.030, 0.026, 2.0, 2.8);
        put("scuttle leg ~", &[[1.358, fy + 0.035, 0.262], [1.366, fy + 0.035, 0.500], [1.400, fy + 0.035, 0.690]], 0.024, 0.024, 2.0, 1.6);
        put("rear lower rail ~", &[[2.660, ry, 0.245], [3.30, ry, 0.250], [3.65, ry, 0.300], [4.050, ry - 0.010, 0.345]], 0.028, 0.032, 2.0, 7.4);
        put("rear upper rail ~", &[[2.700, ry + 0.010, 0.680], [3.30, ry + 0.010, 0.640], [4.050, ry - 0.005, 0.500]], 0.022, 0.024, 2.0, 5.2);
        put("rear brace ~", &[[3.320, ry + 0.003, 0.272], [3.320, ry + 0.008, 0.615]], 0.022, 0.026, 2.0, 1.6);
        put("tail crossmember", &[[4.050, -ry + 0.035, 0.470], [4.050, 0.0, 0.470], [4.050, ry - 0.035, 0.470]], 0.024, 0.024, 2.0, 3.4);
        put("tail upright ~", &[[4.050, ry - 0.009, 0.370], [4.050, ry - 0.007, 0.485]], 0.022, 0.018, 2.0, 0.6);
        put("engine cradle front", &[[2.920, -ry + 0.025, 0.226], [2.920, 0.0, 0.200], [2.920, ry - 0.025, 0.226]], 0.026, 0.022, 2.0, 3.0);
        put("engine cradle rear", &[[3.700, -ry + 0.025, 0.300], [3.700, 0.0, 0.255], [3.700, ry - 0.025, 0.300]], 0.026, 0.022, 2.0, 3.0);
        // the sills stand under the skin wherever that is
        let (x0, x1, fl) = (self.fore, self.aft, self.floor);
        let edge = |x: f32, z: f32, d: f32| f.tuck(f.c(x, 0.95, z), d);
        let low = fl + 0.060;
        let run = |x: f32, z: f32, d: f32| { let y = edge(x, z, d).x; f.c(x, y, z) };
        let mut lay = |n: &str, l: Vec<Vec3>, a: f32, h: f32, mm: f32, kg: f32| b.sheet(n, beam(&l, a, h), self.look, mm, kg * self.kg, &self.bone);
        let d = self.deep;
        lay("main rail ~", vec![run(x0 - 0.02, low, d + 0.040), run(0.5 * (x0 + x1), low, d + 0.040), run(x1 + 0.10, low, d + 0.040)], 0.036, 0.055, 2.2, 11.0);
        lay("sill rail ~", vec![run(x0 + 0.10, low + 0.105, d + 0.036), run(0.5 * (x0 + x1), low + 0.110, d + 0.036), run(x1 - 0.02, low + 0.105, d + 0.036)], 0.026, 0.026, 1.8, 3.6);
        let across = |x: f32, z: f32, d: f32| { let e = run(x, z, d); vec![Vec3::new(-e.x, e.y, e.z), f.c(x, 0.0, z), e] };
        lay("scuttle lower beam", across(x0, fl + 0.050, d + 0.055), 0.028, 0.034, 2.0, 5.2);
        let [cx, cz] = self.cowl;
        let e = f.tuck(f.c(cx + 0.075, 0.95, cz - 0.045), d + 0.045);
        lay("scuttle upper beam", vec![Vec3::new(-e.x, e.y, e.z), f.c(cx + 0.012, -0.36, cz - 0.010), f.c(cx, 0.0, cz), f.c(cx + 0.012, 0.36, cz - 0.010), e], 0.030, 0.026, 1.8, 5.0);
        let top = run(cx + 0.115, cz - 0.055, d + 0.030);
        lay("hinge post ~", vec![run(x0 + 0.085, fl + 0.080, d + 0.038), run(x0 + 0.085, fl + 0.28, d + 0.036), top], 0.028, 0.034, 2.0, 3.0);
        for (i, t) in [0.27f32, 0.57].iter().enumerate() {
            let x = x0 + (x1 - x0) * t;
            lay(&format!("floor cross beam {}", i + 1), across(x, fl - 0.024, d + 0.065), 0.020, 0.016, 2.0, 3.0);
        }
        lay("tunnel rail ~", vec![f.c(x0 + 0.005, self.tunnel - 0.010, fl), f.c(0.5 * (x0 + x1), self.tunnel - 0.010, fl), f.c(x1 - 0.02, self.tunnel - 0.010, fl + 0.01)], 0.018, 0.018, 2.0, 2.4);
        lay("rear bulkhead lower beam", across(x1, fl + 0.050, d + 0.055), 0.028, 0.034, 2.0, 5.2);
        lay("rear bulkhead upper beam", across(x1 + 0.040, self.belt - 0.030, d + 0.060), 0.024, 0.024, 2.0, 4.0);
        lay("lock post ~", vec![run(x1 - 0.035, fl + 0.080, d + 0.036), run(x1 - 0.030, fl + 0.28, d + 0.034), run(x1 + 0.005, self.belt - 0.020, d + 0.030)], 0.028, 0.034, 2.0, 3.0);
        let [hx, hz] = self.hoop;
        let arc: Vec<Vec3> = (0..=24).map(|i| {
            let a = PI * (i as f32 / 24.0);
            let (s, k) = a.sin_cos();
            let p = f.c(hx, 0.0, self.belt) + Vec3::new(k * 1.0, s * (hz + 0.35 - self.belt), 0.0);
            // drawn in from outside until it is under the skin
            let o = f.c(hx, 0.0, self.belt - 0.12);
            let (mut a, mut z) = (0.0, 1.0);
            for _ in 0..24 {
                let m = (a + z) * 0.5;
                if (f.skin)(f.r(o.lerp(p, m))) < -(d + 0.012) { a = m } else { z = m }
            }
            o.lerp(p, a)
        }).collect();
        lay("hoop frame", arc, 0.022, 0.017, 1.8, 7.0);
        let [p, q, s] = self.pillar.map(|p| f.tuck(f.c(p[0], p[1], p[2]), 0.030));
        lay("screen pillar ~", vec![top.lerp(p, 0.35), p, q, s], 0.018, 0.020, 1.6, 3.0);
        let mat = &self.shell;
        let k = self.kg;
        b.stage = 1;
        let half = edge(0.5 * (x0 + x1), fl + 0.05, d + 0.075).x;
        b.sheet("floor tub", Mesh::grid(66, 74, |s, t| {
            let (x, y) = (x0 + 0.017 + (x1 - x0 - 0.025) * s, -half + 2.0 * half * t);
            f.c(x, y, self.carpet(x, y) + 0.004 * ((x * 70.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(self.tunnel + 0.09, self.tunnel + 0.12, y.abs()) * ease(half - 0.02, half - 0.07, y.abs()))
        }), Finish::Under, self.mm, 14.0 * k, mat);
        let wall = |xa: f32, xb: f32, z0: f32, z1: f32, d: f32| Mesh::grid(34, 66, move |s, t| {
            let (x, z) = (xa + (xb - xa) * s, z0 + (z1 - z0) * s);
            let wide = f.tuck(f.c(x, 0.95, z), d).x;
            let y = -wide + 2.0 * wide * t;
            let swage = 0.006 * ((s * 24.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.04, 0.10, s) * ease(0.96, 0.9, s);
            f.c(x + swage, y, z)
        });
        b.sheet("front bulkhead", wall(x0 + 0.002, cx + 0.002, fl + 0.090, cz - 0.012, d + 0.055), Finish::Under, self.mm, 7.0 * k, mat);
        b.sheet("engine bulkhead", wall(x1 + 0.012, x1 + 0.052, fl + 0.070, self.belt + 0.075, d + 0.060), Finish::Under, self.mm * 0.8, 6.5 * k, mat);
        for (n, x, inside, kg, h) in [("front wheel tub ~", f.axle, fy + 0.090, 3.4, self.arch[0]), ("rear wheel tub ~", f.rear, ry + 0.045, 3.8, self.arch[1])] {
            let rad = h - 0.290;
            b.sheet(n, Mesh::grid(52, 24, |s, t| {
                let w = PI * (s * 1.06 - 0.03);
                let (k, h) = (w.cos(), w.sin());
                let (x1, z) = (x - rad * 1.02 * k, 0.290 + rad * h.max(-0.12));
                let y = (f.side(x1, z.max(0.24), 0.0).x - 0.020).max(inside + 0.02);
                if t < 0.6 { f.c(x1, y + (inside - y) * t / 0.6, z) } else { f.c(x + (x1 - x) * (1.0 - 0.8 * (t - 0.6)), inside - 0.004 * (t - 0.6), z - (z - 0.33) * 0.5 * (t - 0.6)) }
            }), Finish::Black, 2.5, kg, &crate::tailor::plastic());
        }
        b.stage = 7;
        b.sheet("undertray", Mesh::grid(34, 50, |s, t| f.c(self.ends[0] + 0.04 + (f.axle - self.ends[0] - 0.13) * s, (-fy - 0.04) * (1.0 - 2.0 * t), fl + 0.026 - 0.018 * s)), Finish::Black, 1.2, 2.2, &crate::tailor::alloy());
        self.joints(b);
    }

    /// Height of the floor with its tunnel and the slope for the feet.
    pub fn carpet(&self, x: f32, y: f32) -> f32 {
        let t = self.tunnel;
        self.floor + 0.205 * ease(t + 0.065, t - 0.005, y.abs()) * (1.0 - 0.2 * (x - self.fore) / (self.aft - self.fore)) + 0.10 * ease(self.fore + 0.20, self.fore + 0.02, x) * ease(t, t + 0.07, y.abs())
    }

    fn joints(&self, b: &mut Bench) {
        let s = 0.55 + 0.45 * self.fat;
        for (x, y, reach, kn) in [
            ("front lower crossmember", "front lower rail ~", 0.07, 25.0), ("front upper crossmember", "front upper rail ~", 0.07, 25.0), ("front axle crossmember", "front lower rail ~", 0.07, 32.0),
            ("front post ~", "front lower rail ~", 0.06, 18.0), ("front post ~", "front upper rail ~", 0.06, 18.0), ("front brace ~", "front lower rail ~", 0.06, 25.0), ("front brace ~", "front upper rail ~", 0.06, 25.0),
            ("front lower rail ~", "scuttle lower beam", 0.07, 43.0), ("front upper rail ~", "scuttle leg ~", 0.07, 36.0), ("scuttle leg ~", "scuttle lower beam", 0.06, 29.0), ("scuttle leg ~", "scuttle upper beam", 0.12, 29.0),
            ("scuttle lower beam", "main rail ~", 0.09, 47.0), ("hinge post ~", "main rail ~", 0.09, 36.0), ("hinge post ~", "sill rail ~", 0.08, 25.0), ("hinge post ~", "scuttle upper beam", 0.10, 36.0),
            ("floor cross beam 1", "main rail ~", 0.10, 25.0), ("floor cross beam 2", "main rail ~", 0.10, 25.0), ("tunnel rail ~", "scuttle lower beam", 0.07, 22.0), ("tunnel rail ~", "rear bulkhead lower beam", 0.07, 22.0), ("tunnel rail ~", "floor cross beam 1", 0.04, 18.0), ("tunnel rail ~", "floor cross beam 2", 0.04, 18.0),
            ("rear bulkhead lower beam", "main rail ~", 0.09, 47.0), ("lock post ~", "main rail ~", 0.09, 36.0), ("lock post ~", "sill rail ~", 0.08, 25.0), ("lock post ~", "rear bulkhead upper beam", 0.12, 32.0), ("hoop frame", "lock post ~", 0.23, 32.0), ("hoop frame", "rear bulkhead upper beam", 0.14, 29.0),
            ("rear lower rail ~", "rear bulkhead lower beam", 0.07, 43.0), ("rear upper rail ~", "rear bulkhead upper beam", 0.09, 36.0), ("rear brace ~", "rear lower rail ~", 0.06, 25.0), ("rear brace ~", "rear upper rail ~", 0.06, 25.0),
            ("tail crossmember", "rear upper rail ~", 0.09, 25.0), ("tail upright ~", "rear lower rail ~", 0.06, 22.0), ("tail upright ~", "rear upper rail ~", 0.06, 22.0), ("engine cradle front", "rear lower rail ~", 0.06, 32.0), ("engine cradle rear", "rear lower rail ~", 0.07, 32.0),
            ("screen pillar ~", "hinge post ~", 0.12, 29.0),
        ] {
            b.weld(x, y, reach, 0.020, kn * s);
        }
        for (x, y, reach) in [
            ("floor tub", "main rail ~", 0.09), ("floor tub", "floor cross beam 1", 0.04), ("floor tub", "floor cross beam 2", 0.04), ("floor tub", "scuttle lower beam", 0.08), ("floor tub", "rear bulkhead lower beam", 0.07), ("front bulkhead", "scuttle lower beam", 0.07), ("front bulkhead", "scuttle upper beam", 0.06), ("front bulkhead", "scuttle leg ~", 0.06), ("front bulkhead", "hinge post ~", 0.11),
            ("engine bulkhead", "rear bulkhead lower beam", 0.06), ("engine bulkhead", "rear bulkhead upper beam", 0.06), ("engine bulkhead", "lock post ~", 0.11), ("undertray", "front lower rail ~", 0.06), ("front wheel tub ~", "front upper rail ~", 0.14), ("rear wheel tub ~", "rear upper rail ~", 0.14),
        ] {
            b.weld(x, y, reach, 0.05, 4.5);
        }
        for (axle, ax, y) in [("front", self.form.axle, self.rails[0]), ("rear", self.form.rear, self.rails[1])] {
            for s in [-1.0f32, 1.0] {
                b.bolt(&format!("{axle} lower wishbone ~"), &format!("{axle} lower rail ~"), self.form.c(ax + 0.15 * s, y + 0.012, self.floor + 0.050), 28.0);
                b.bolt(&format!("{axle} upper wishbone ~"), &format!("{axle} upper rail ~"), self.form.c(ax + 0.10 * s, y + 0.012, self.z(if axle == "front" { 0.515 } else { 0.640 })), 25.0);
            }
        }
    }

    /// Wishbones all round, hung from the rails, and the rack ahead of the front ones.
    pub fn legs(&self, b: &mut Bench, track: [f32; 2], hub: [f32; 2], disc: [f32; 2]) {
        b.stage = 2;
        for (i, (axle, x)) in [("front", self.form.axle), ("rear", self.form.rear)].into_iter().enumerate() {
            let inner = self.rails[i] + 0.040;
            let high = self.z([0.515, 0.640][i]).min(hub[i] + 0.21);
            let spring = self.form.c(x + if i == 0 { 0.0 } else { 0.05 }, inner + 0.050, hub[i] + [0.26, 0.31][i]);
            wishbones(b, &Leg { axle, hub: self.form.c(x, track[i] * 0.5, hub[i]), inner, high, low: self.floor + 0.050, span: 0.15, disc: disc[i], spring, kg: 1.0 });
        }
        let (x, z) = (self.form.axle - 0.150, hub[0] - 0.01);
        let (y, end) = (self.rails[0] - 0.02, self.form.c(self.form.axle, track[0] * 0.5 - 0.095, z));
        let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
        let e = end + Vec3::Z * 0.105;
        b.lump("steering rack", rod(self.form.c(x, -y, z), self.form.c(x, y, z), 0.021).with(&rod(self.form.c(x, y, z), e, 0.008)).with(&rod(self.form.c(x, -y, z), flip(e), 0.008)), Finish::Alloy, 7.5, "steering rack");
        b.bolt("steering rack", "front lower rail ~", self.form.c(x, y - 0.03, z - 0.02), 14.0);
    }
}

/// A hardtop with a vee-eight in front, unit body, leaf springs behind.
pub(crate) struct Coupe {
    pub form: Form,
    /// x of the frame that holds the radiator, of the bulkhead, of the post the door shuts on,
    /// of the wall behind the back seat, and of the panel under the boot lid.
    pub front: f32,
    pub wall: f32,
    pub post: f32,
    pub seat: f32,
    pub back: f32,
    pub floor: f32,
    /// Height of the beam under the screen, of the belt, and of the boot floor.
    pub cowl: f32,
    pub belt: f32,
    pub boot: f32,
    /// Screen pillar from foot to top, and the post behind the rear side glass from top to foot.
    pub pillar: [[f32; 3]; 3],
    pub quarter: [[f32; 3]; 3],
    pub rails: f32,
    pub track: [f32; 2],
    pub tyre: Tyre,
    pub kg: f32,
    /// Top of the radiator frame.
    pub brow: f32,
    /// Where bumper brackets end: x, y, z ahead and behind.
    pub bumpers: [[f32; 3]; 2],
}

impl Coupe {
    /// Only what the panels of a car on some other frame need to know.
    pub fn outline(form: Form, [wall, post]: [f32; 2], [floor, belt]: [f32; 2], pillar: [[f32; 3]; 3], end: f32, kg: f32) -> Self {
        let tyre = Tyre { r: 0.33, wide: 0.2, bead: 0.19, hub: 0.32, blocks: false };
        Self { form, front: 0.0, wall, post, seat: post, back: form.tail, floor, cowl: belt, belt, boot: belt, pillar, quarter: [[post, 0.5, belt], [post, 0.5, belt], [end, 0.5, belt]], rails: 0.4, track: [1.5; 2], tyre, kg, brow: belt, bumpers: [[0.0; 3]; 2] }
    }

    pub fn floor_at(&self, x: f32, y: f32) -> f32 {
        self.floor + (0.225 - 0.105 * ease(self.wall, self.post + 0.4, x)) * ease(0.21, 0.10, y.abs()) + 0.13 * ease(self.wall + 0.18, self.wall, x) * ease(0.10, 0.21, y.abs())
    }

    pub fn build(&self, b: &mut Bench) {
        let f = self.form;
        let (mild, hot, k, fl, ry) = (mild(), hot(), self.kg, self.floor, self.rails);
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let edge = |x: f32, z: f32, d: f32| f.c(x, f.side(x, z, 0.0).x - d, z);
        let (ax, rx, w) = (f.axle, f.rear, self.wall);
        b.stage = 0;
        let u = Finish::Under;
        let hub = self.tyre.hub;
        // a kink ahead of the bulkhead, where it is meant to give
        b.sheet("front rail ~", beam(&[c(self.front - 0.05, ry, fl + 0.165), c(ax - 0.33, ry, fl + 0.165), c(ax + 0.05, ry - 0.005, fl + 0.145), c(w - 0.18, ry - 0.005, fl + 0.090), c(w + 0.18, ry - 0.005, fl + 0.012)], 0.040, 0.058), u, 2.3, 17.0 * k, &hot);
        let mid = 0.5 * (ry + edge(w + 0.18, fl + 0.05, 0.12).x);
        b.sheet("front torque box ~", boxed(c(w + 0.17, mid, fl + 0.022), [(mid - ry).abs() + 0.02, 0.045, 0.16], 0.012), u, 1.6, 6.5 * k, &hot);
        let sill = |x: f32| edge(x, fl + 0.055, 0.062);
        let (s0, s1) = (w - 0.02, rx - 0.44);
        b.sheet("sill ~", beam(&[sill(s0), sill(0.5 * (s0 + s1)), sill(s1)], 0.046, 0.066), u, 1.5, 21.0 * k, &hot);
        b.sheet("rear torque box ~", boxed(c(s1 - 0.12, mid, fl + 0.026), [(mid - ry).abs() + 0.02, 0.045, 0.14], 0.012), u, 1.6, 6.0 * k, &hot);
        b.sheet("rear rail ~", beam(&[c(s1 - 0.20, ry + 0.02, fl + 0.025), c(s1 + 0.05, ry + 0.02, fl + 0.080), c(rx - 0.18, ry + 0.02, hub + 0.155), c(rx + 0.08, ry + 0.02, hub + 0.170), c(rx + 0.40, ry + 0.02, self.boot - 0.045), c(self.back - 0.06, ry + 0.02, self.boot - 0.050)], 0.034, 0.046), u, 1.8, 13.5 * k, &hot);
        let swage = |y: f32, e: f32| 0.006 * ((y * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * e;
        let wide = |x: f32| edge(x, fl + 0.05, 0.115).x;
        let floor = |a: f32, z: f32| Mesh::grid(((z - a) / 0.022) as usize, 74, move |s, t| {
            let x = a + (z - a) * s;
            let y = wide(x.clamp(w + 0.05, s1)) * (2.0 * t - 1.0);
            f.c(x, y, self.floor_at(x, y) + swage(y, ease(0.22, 0.26, y.abs()) * ease(0.72, 0.66, y.abs()) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s)))
        });
        b.sheet("front floor", floor(w, self.post + 0.02), u, 1.0, 19.0 * k, &mild);
        b.sheet("rear floor", floor(self.post + 0.01, s1 - 0.02).with(&Mesh::grid(10, 74, |s, t| {
            let y = wide(s1 - 0.05) * (2.0 * t - 1.0);
            f.c(s1 - 0.02 + 0.04 * s, y, self.floor_at(s1 - 0.02, y) + (self.boot + 0.02 - self.floor_at(s1 - 0.02, y)) * s)
        })).weld(6e-3), u, 1.0, 13.0 * k, &mild);
        let bw = |x: f32| (edge(x.min(self.back - 0.12), self.boot + 0.03, 0.075).x).min(ry + 0.20);
        b.sheet("boot floor", Mesh::grid(76, 66, |s, t| {
            let x = s1 + 0.01 + (self.back - 0.015 - s1) * s;
            let y = bw(x) * (2.0 * t - 1.0);
            let axle = 0.10 * ease(rx - 0.42, rx - 0.20, x) * ease(rx + 0.40, rx + 0.18, x);
            f.c(x, y, self.boot + axle + swage(y, ease(0.0, 0.05, s) * ease(1.0, 0.95, s)))
        }), u, 0.9, 17.0 * k, &mild);
        for (i, x) in [w + 0.42, w + 0.86, (self.post + 0.22).min(s1 + 0.03)].into_iter().enumerate() {
            b.sheet(&format!("floor crossmember {}", i + 1), Mesh::grid(60, 6, |s, t| {
                let y = wide(x) * (2.0 * s - 1.0);
                f.c(x + 0.05 * (t * 2.0 - 1.0), y, self.floor_at(x, y) - 0.002 - 0.045 * ease(0.0, 0.2, t) * ease(1.0, 0.8, t))
            }), u, 1.4, 4.6 * k, &hot);
        }
        let across = |x: f32, y: f32, z: f32| vec![c(x, -y, z), c(x, 0.0, z), c(x, y, z)];
        b.sheet("rear crossmember", beam(&across(rx + 0.52, ry, self.boot - 0.050), 0.036, 0.036), u, 1.5, 5.0 * k, &hot);
        b.sheet("lower back", Mesh::grid(16, 70, |s, t| {
            let z = self.boot - 0.03 + 0.24 * s;
            let y = bw(self.back) * (2.0 * t - 1.0);
            c(self.back - 0.030 * (y / 0.8).powi(2), y, z)
        }), Finish::Paint, 0.9, 4.0 * k, &mild);
        b.stage = 1;
        let wall = |x: f32, lo: f32, hi: f32, d: f32| Mesh::grid(((hi - lo) / 0.018) as usize, 70, move |s, t| {
            let e = ease(0.0, 0.08, s) * ease(1.0, 0.92, s);
            let z = lo + (hi - lo) * s;
            f.c(x + 0.007 * ((s * (hi - lo) * 60.0).sin() * 3.0).clamp(-1.0, 1.0) * e, edge(x, z.min(0.80), d).x * (2.0 * t - 1.0), z)
        });
        b.sheet("bulkhead", wall(w, fl + 0.12, self.cowl - 0.030, 0.085), Finish::Paint, 1.1, 14.0 * k, &mild);
        let e = f.tuck(c(w + 0.15, 0.95, self.cowl - 0.055), 0.085);
        let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
        b.sheet("scuttle box", beam(&[flip(e), c(w + 0.075, -0.4, self.cowl - 0.030), c(w + 0.055, 0.0, self.cowl - 0.025), c(w + 0.075, 0.4, self.cowl - 0.030), e], 0.060, 0.036), u, 1.0, 9.0 * k, &mild);
        b.sheet("rear seat wall", Mesh::grid(26, 70, |s, t| {
            let z = self.boot + 0.01 + (self.belt - 0.035 - self.boot) * s;
            c(self.seat + 0.10 * s, (ry + 0.19) * (2.0 * t - 1.0), z)
        }), u, 0.8, 7.0 * k, &mild);
        let shelf = self.quarter[2][0];
        b.sheet("parcel shelf", Mesh::grid(20, 60, |s, t| {
            let x = self.seat + 0.09 + (shelf + 0.10 - self.seat - 0.09) * s;
            c(x, (ry + 0.19) * (2.0 * t - 1.0), self.belt - 0.030)
        }), Finish::Carpet, 0.8, 5.5 * k, &mild);
        let post = |l: Vec<Vec3>, w: f32, d: f32| Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0);
        let top = edge(w + 0.17, self.cowl - 0.055, 0.080);
        b.sheet("hinge post ~", post(vec![edge(w + 0.155, fl + 0.07, 0.085), edge(w + 0.155, fl + 0.32, 0.080), top], 0.040, 0.050), u, 1.4, 6.5 * k, &hot);
        b.sheet("lock post ~", post(vec![edge(self.post + 0.055, fl + 0.07, 0.075), edge(self.post + 0.055, fl + 0.32, 0.072), edge(self.post + 0.065, self.belt - 0.09, 0.075)], 0.030, 0.044), u, 1.5, 6.0 * k, &hot);
        let [p0, p1, p2] = self.pillar.map(|p| f.tuck(c(p[0], p[1], p[2]), 0.034));
        b.sheet("screen pillar ~", post(vec![top.lerp(p0, 0.45), p0, p1, p2], 0.018, 0.020), u, 1.4, 3.0 * k, &hot);
        let [q0, q1, q2] = self.quarter.map(|p| f.tuck(c(p[0], p[1], p[2]), 0.052));
        let foot = edge(q2.z.mul_add(-1.0, f.axle).min(rx - 0.10), self.belt - 0.20, 0.10);
        b.sheet("rear post ~", post(vec![q0, q1, q2, foot], 0.026, 0.044), u, 1.3, 7.5 * k, &hot);
        let r0 = f.tuck(p2 - Vec3::Z * 0.02, 0.040);
        let r1 = f.tuck(p2.lerp(q0, 0.5) + Vec3::Y * 0.02, 0.040);
        b.sheet("roof rail ~", post(vec![r0, r1, q0], 0.022, 0.016), u, 1.2, 4.0 * k, &hot);
        let bow = |x: f32, w: f32, d: f32| Mesh::grid(8, 50, move |s, t| {
            let xx = x + w * (s * 2.0 - 1.0);
            let y = (f.tuck(f.c(xx, 0.8, f.top(xx, 0.3, 0.0).y - 0.035), 0.055).x) * (2.0 * t - 1.0);
            let p = f.top(xx, y.abs() * 0.999, 0.0);
            Vec3::new(y, p.y - d - 0.018 * (s * PI).sin(), p.z)
        });
        let x_of = |p: Vec3| f.axle - p.z;
        b.sheet("screen header", bow(x_of(p2) + 0.055, 0.035, 0.016), u, 1.2, 2.6 * k, &mild);
        b.sheet("rear header", bow(x_of(q0) - 0.045, 0.035, 0.016), u, 1.0, 2.2 * k, &mild);
        b.sheet("roof bow", bow(0.5 * (x_of(p2) + x_of(q0)), 0.028, 0.012), u, 0.8, 1.2, &mild);
        let arch = |x: f32, y0: f32, rw: f32, h0: f32, rh: f32| Mesh::grid(46, 14, move |s, t| {
            let (co, n) = ((s * PI).cos(), (s * PI).sin().max(0.0));
            let (xx, z) = (x - rw * co.signum() * co.abs().powf(0.75), h0 + rh * n.powf(0.75));
            let y1 = f.side(xx, z, 0.0).x - 0.016;
            f.c(xx, y0 + (y1 - y0) * t, z)
        }).with(&Mesh::grid(46, 12, move |s, t| {
            let (co, n) = ((s * PI).cos(), (s * PI).sin().max(0.0));
            f.c(x - rw * co.signum() * co.abs().powf(0.75), y0, h0 + rh * n.powf(0.75) * t)
        })).weld(1e-4);
        b.sheet("rear wheelhouse ~", arch(rx, ry + 0.09, 0.385, hub - 0.03, 0.375), u, 0.9, 7.0 * k, &mild);
        let ay = ry + 0.115;
        let (a0, a1) = (self.front + 0.02, w - 0.012);
        b.sheet("apron ~", Mesh::grid(54, 26, |s, t| {
            let x = a0 + (a1 - a0) * s;
            let hi = f.top(x, ay + 0.02, 0.0).y - 0.055;
            let lo = fl + 0.17;
            if t < 0.7 { c(x, ay + 0.02 * (t / 0.7), lo + (hi - lo) * t / 0.7) } else {
                let out = edge(x, hi, 0.050).x;
                c(x, ay + 0.02 + (out - ay - 0.02) * (t - 0.7) / 0.3, hi)
            }
        }), Finish::Paint, 1.1, 10.0 * k, &mild);
        b.sheet("front wheelhouse ~", arch(ax, ay + 0.02, 0.375, hub - 0.03, 0.365), Finish::Black, 0.9, 4.5 * k, &mild);
        let (lo, hi, sy) = (fl + 0.09, self.brow, edge(self.front, 0.60, 0.085).x);
        let support = Mesh::grid(28, 80, |s, t| c(self.front, sy * (2.0 * t - 1.0), lo + (hi - lo) * s)).drop(|p| (p.x.abs() - 0.33).max(lo + 0.055 - p.y).max(p.y - hi + 0.050));
        b.sheet("radiator support", support.hem(0.004, 0.026, |p| p.x.abs() < sy - 0.01), Finish::Paint, 1.3, 8.0 * k, &mild);
        b.sheet("front crossmember", beam(&[c(ax + 0.02, -ry, fl + 0.075), c(ax + 0.02, -0.25, fl + 0.022), c(ax + 0.02, 0.0, fl + 0.018), c(ax + 0.02, 0.25, fl + 0.022), c(ax + 0.02, ry, fl + 0.075)], 0.085, 0.038), u, 2.6, 17.0 * k, &hot);
        b.sheet("gearbox crossmember", beam(&across(w + 0.32, ry + 0.04, fl - 0.012), 0.045, 0.018), u, 2.4, 5.5 * k, &hot);
        b.stage = 8;
        let [m, n] = self.bumpers;
        b.sheet("front bumper bracket ~", beam(&[c(m[0], m[1], m[2]), c(0.5 * (m[0] + self.front), 0.5 * (m[1] + ry), 0.5 * (m[2] + fl + 0.165)), c(self.front + 0.03, ry, fl + 0.165)], 0.010, 0.034), u, 4.0, 2.4 * k, &hot);
        b.sheet("rear bumper bracket ~", beam(&[c(self.back - 0.16, ry + 0.02, self.boot - 0.050), c(0.5 * (n[0] + self.back - 0.08), 0.5 * (n[1] + ry + 0.02), 0.5 * (n[2] + self.boot - 0.05)), c(n[0], n[1], n[2])], 0.010, 0.030), u, 4.0, 2.2 * k, &hot);
        self.joints(b);
    }

    fn joints(&self, b: &mut Bench) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        for (x, y, reach, kn) in [
            ("front rail ~", "front torque box ~", 0.16, 12.0), ("front rail ~", "front floor", 0.10, 9.0), ("front rail ~", "bulkhead", 0.10, 10.0), ("front torque box ~", "sill ~", 0.09, 12.0), ("front torque box ~", "front floor", 0.12, 9.0),
            ("rear torque box ~", "sill ~", 0.09, 12.0), ("rear torque box ~", "rear floor", 0.09, 9.0), ("rear torque box ~", "rear rail ~", 0.09, 12.0), ("rear rail ~", "boot floor", 0.09, 9.0), ("rear rail ~", "rear floor", 0.09, 9.0),
            ("sill ~", "front floor", 0.09, 9.0), ("sill ~", "rear floor", 0.09, 9.0), ("front floor", "rear floor", 0.03, 7.0), ("front floor", "bulkhead", 0.05, 8.0), ("boot floor", "rear floor", 0.05, 7.0),
            ("floor crossmember 1", "front floor", 0.02, 7.0), ("floor crossmember 2", "front floor", 0.02, 7.0), ("floor crossmember 3", "rear floor", 0.02, 7.0), ("rear crossmember", "rear rail ~", 0.06, 10.0),
            ("rear seat wall", "boot floor", 0.07, 7.0), ("rear seat wall", "parcel shelf", 0.03, 6.0), ("scuttle box", "bulkhead", 0.09, 8.0), ("scuttle box", "scuttle panel", 0.08, 7.0),
            ("hinge post ~", "sill ~", 0.09, 11.0), ("hinge post ~", "bulkhead", 0.14, 9.0), ("hinge post ~", "scuttle box", 0.10, 10.0), ("lock post ~", "sill ~", 0.09, 11.0), ("lock post ~", "quarter panel ~", 0.09, 9.0),
            ("rear post ~", "roof rail ~", 0.07, 9.0), ("rear post ~", "quarter panel ~", 0.10, 8.0), ("rear post ~", "parcel shelf", 0.20, 7.0), ("rear post ~", "rear wheelhouse ~", 0.17, 8.0),
            ("screen pillar ~", "hinge post ~", 0.09, 10.0), ("screen pillar ~", "scuttle box", 0.13, 9.0), ("screen pillar ~", "roof", 0.07, 7.0), ("screen pillar ~", "roof rail ~", 0.07, 9.0), ("screen pillar ~", "screen header", 0.09, 8.0),
            ("roof rail ~", "roof", 0.07, 7.0), ("roof rail ~", "screen header", 0.09, 7.0), ("roof rail ~", "rear header", 0.11, 7.0), ("screen header", "roof", 0.05, 6.0), ("rear header", "roof", 0.05, 6.0), ("roof bow", "roof", 0.05, 2.0), ("roof bow", "roof rail ~", 0.09, 5.0),
            ("quarter panel ~", "roof", 0.05, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.05, 7.0), ("lower back", "boot floor", 0.07, 7.0), ("lower back", "quarter panel ~", 0.23, 7.0), ("rear wheelhouse ~", "boot floor", 0.13, 7.0),
            ("apron ~", "front rail ~", 0.13, 8.0), ("apron ~", "bulkhead", 0.06, 7.0), ("radiator support", "apron ~", 0.09, 7.0), ("radiator support", "front rail ~", 0.09, 10.0), ("front crossmember", "front rail ~", 0.09, 14.0), ("front wheelhouse ~", "apron ~", 0.07, 6.0),
            ("hood frame", "hood", 0.03, 4.0), ("boot lid frame", "boot lid", 0.03, 4.0),
        ] {
            b.weld(x, y, reach, 0.045, kn);
        }
        for (x, y, reach) in [("windscreen", "roof", 0.06), ("windscreen", "scuttle panel", 0.05), ("rear window", "roof", 0.05)] {
            b.weld(x, y, reach, 0.05, 2.5);
        }
        b.weld("front wing ~", "apron ~", 0.09, 0.15, 9.0);
        b.weld("front wing ~", "hinge post ~", 0.15, 0.12, 8.0);
        b.weld("front wing ~", "radiator support", 0.13, 0.12, 8.0);
        b.weld("front wing ~", "scuttle panel", 0.08, 0.10, 6.0);
        for d in [-0.018, 0.018] {
            b.bolt("front bumper bracket ~", "front rail ~", c(self.front, self.rails, self.floor + 0.165 + d), 22.0);
            b.bolt("rear bumper bracket ~", "rear rail ~", c(self.back - 0.12, self.rails + 0.02, self.boot - 0.050 + d), 22.0);
        }
        // doors on two hinges and a latch
        let (w, p) = (self.wall, self.post);
        for z in [self.floor + 0.20, self.belt - 0.20] {
            b.bolt("front door ~", "hinge post ~", f.side(w + 0.215, z, -0.02), 20.0);
        }
        b.bolt("front door ~", "lock post ~", f.side(p - 0.005, self.belt - 0.22, -0.02), 11.0);
    }

    /// Engine, gearbox, axles, tank, exhaust and what sits under the hood. The engine stands
    /// `set` behind the axle; `paint` says how each of its parts is finished.
    pub fn works(&self, b: &mut Bench, set: f32, size: f32, paint: impl Fn(&str, Finish) -> Finish, disc: bool) {
        self.power(b, set, size, paint);
        self.bay(b, set);
        self.front_legs(b, disc);
        self.live_axle(b, size);
        self.mounts(b);
        self.exhausts(b, set);
        self.tank(b);
    }

    /// The shared vee-eight with its gearbox.
    pub fn power(&self, b: &mut Bench, set: f32, size: f32, paint: impl Fn(&str, Finish) -> Finish) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (ax, w, fl) = (self.form.axle, self.wall, self.floor);
        b.stage = 4;
        let crank = c(ax + set, 0.0, fl + 0.195);
        motor(b, |d| crank + d * size, size * size * size * 0.86, &[], paint);
        let (g0, g1) = (ax + set + 0.29 * size, w + 0.46);
        b.lump("gearbox", turned(c(g0, 0.0, fl + 0.180), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.175], [0.10, 0.165], [0.19, 0.125], [0.44, 0.108], [0.50, 0.075], [g1 - g0, 0.055], [g1 - g0, 0.0]], 36).with(&boxed(c(g0 + 0.31, 0.0, fl + 0.075), [0.125, 0.032, 0.14], 0.015)), Finish::Alloy, 58.0 * size * size, "engine");
    }

    /// Radiator, battery, servo, heater and wiper motor.
    pub fn bay(&self, b: &mut Bench, set: f32) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (ax, w, fl, ry) = (f.axle, self.wall, self.floor, self.rails);
        b.stage = 4;
        radiator(b, c(self.front + 0.062, 0.0, 0.5 * (self.brow + fl + 0.10)), [0.335, 0.5 * (self.brow - fl - 0.10) - 0.045], 0.0, 17.0);
        let (rt, rb) = (self.brow - 0.10, fl + 0.20);
        b.rides("radiator hoses", Mesh::tube(&path(&[c(self.front + 0.085, 0.27, rt), c(self.front + 0.16, 0.22, rt + 0.01), c(ax + set - 0.30, 0.10, rt - 0.03)], 0.01), 0.020, 16).with(&Mesh::tube(&path(&[c(self.front + 0.085, -0.27, rb), c(self.front + 0.17, -0.20, rb), c(ax + set - 0.30, -0.10, rb + 0.06)], 0.01), 0.022, 16)), Finish::Rubber, 2.4, "radiator");
        let by = -(ry + 0.02);
        battery(b, c(self.front + 0.20, by, self.brow - 0.17), 18.0);
        b.sheet("battery tray", boxed(c(self.front + 0.20, by - 0.02, self.brow - 0.273), [0.115, 0.006, 0.150], 0.004), Finish::Black, 1.5, 1.0, &mild());
        b.weld("battery tray", "apron right", 0.06, 0.05, 6.0);
        for x in [0.13, 0.27] {
            b.bolt_once("battery", "battery tray", c(self.front + x, by, self.brow - 0.268), 4.0);
        }
        servo(b, c(w - 0.004, 0.40, self.cowl - 0.225));
        b.lump("heater box", boxed(c(w - 0.060, -0.30, self.cowl - 0.215), [0.20, 0.10, 0.048], 0.02).with(&turned(c(w - 0.075, -0.36, self.cowl - 0.225), Vec3::Z, &[[0.0, 0.0], [0.0, 0.080], [0.085, 0.075], [0.095, 0.0]], 32)), Finish::Black, 10.0, "heater box");
        b.lump("wiper motor", turned(c(w - 0.006, 0.10, self.cowl - 0.11), Vec3::Z, &[[0.0, 0.0], [0.0, 0.040], [0.05, 0.040], [0.055, 0.032], [0.12, 0.032], [0.125, 0.0]], 28), Finish::Black, 2.0, "wiper motor");
        for y in [0.35, 0.45] {
            b.bolt_once("brake servo", "bulkhead", c(w, y, self.cowl - 0.225), 9.0);
        }
        b.bolt_once("heater box", "bulkhead", c(w - 0.006, -0.20, self.cowl - 0.20), 6.0);
        b.bolt_once("heater box", "bulkhead", c(w - 0.006, -0.42, self.cowl - 0.24), 6.0);
        b.bolt_once("wiper motor", "bulkhead", c(w, 0.10, self.cowl - 0.11), 5.0);
        b.bolt_once("radiator", "radiator support", c(self.front + 0.02, 0.335, rt), 6.0);
        b.bolt_once("radiator", "radiator support", c(self.front + 0.02, -0.335, rt), 6.0);
        b.bolt("radiator", "radiator support", c(self.front + 0.02, 0.335, rb), 6.0);
    }

    /// Two wishbones and a coil at each front wheel, and the steering box.
    pub fn front_legs(&self, b: &mut Bench, disc: bool) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (ax, fl, ry, hub) = (f.axle, self.floor, self.rails, self.tyre.hub);
        // legs
        let to = c(ax, self.track[0] * 0.5, hub);
        b.stage = 3;
        wishbones(b, &Leg { axle: "front", hub: to, inner: ry + 0.045, high: hub + 0.185, low: fl + 0.075, span: 0.15, disc: if disc { 0.138 } else { 0.132 }, spring: c(ax, ry + 0.085, hub + 0.38), kg: 1.35 });
        for s in [-0.15f32, 0.15] {
            b.bolt("front lower wishbone ~", if s < 0.0 { "front rail ~" } else { "front crossmember" }, c(ax + s, ry + 0.02, fl + 0.080), 26.0);
            b.bolt("front upper wishbone ~", "front rail ~", c(ax + s * 0.7, ry + 0.01, hub + 0.170), 26.0);
        }
        b.bolt("front upper wishbone ~", "apron ~", c(ax, ry + 0.075, hub + 0.185), 16.0);
        let knuckle = to + Vec3::new(-0.10, -0.055, -0.115);
        let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
        b.lump("steering box", boxed(c(ax + 0.215, ry - 0.085, fl + 0.215), [0.044, 0.055, 0.085], 0.018).with(&rod(c(ax + 0.215, ry - 0.09, fl + 0.185), c(ax + 0.215, ry - 0.09, fl + 0.085), 0.016)).with(&rod(c(ax + 0.215, ry - 0.09, fl + 0.085), c(ax + 0.215, -ry + 0.09, fl + 0.085), 0.012)).with(&rod(c(ax + 0.215, ry - 0.09, fl + 0.085), knuckle, 0.010)).with(&rod(c(ax + 0.215, -ry + 0.09, fl + 0.085), flip(knuckle), 0.010)), Finish::Iron, 17.0, "steering box");
        for x in [0.17, 0.26] {
            b.bolt_once("steering box", "front rail left", c(ax + x, ry - 0.045, fl + 0.190), 14.0);
        }
    }

    /// A live axle on leaves; its shaft slides in the gearbox, so it never props the engine.
    pub fn live_axle(&self, b: &mut Bench, size: f32) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (rx, fl, ry, hub, g1) = (f.rear, self.floor, self.rails, self.tyre.hub, self.wall + 0.46);
        let r = c(rx, 0.0, hub);
        let half = self.track[1] * 0.5;
        b.lump("rear axle", rod(r - Vec3::X * (half - 0.07), r + Vec3::X * (half - 0.07), 0.038).with(&blob(Vec3::new(0.145, 0.135, 0.140)).moved(r)).with(&turned(r + Vec3::Z * 0.10, Vec3::Z, &[[0.0, 0.095], [0.08, 0.062], [0.17, 0.048], [0.18, 0.0]], 28)).with(&boxed(r - Vec3::Z * 0.125, [0.095, 0.095, 0.012], 0.010)), Finish::Black, 74.0 * size, "rear axle");
        b.inner("propeller shaft", rod(c(g1, 0.0, fl + 0.175), c(rx - 0.27, 0.0, hub + 0.005), 0.036), Finish::Under, 11.0, "rear axle");
        let ly = ry + 0.062;
        let mut leaves = Mesh::default();
        for i in 0..5 {
            let half = 0.66 - 0.115 * i as f32;
            let l: Vec<Vec3> = (0..=30).map(|k| {
                let x = half * (k as f32 / 15.0 - 1.0);
                c(rx + x, ly, hub - 0.060 - 0.0072 * i as f32 + 0.115 * (x / 0.66).powi(2))
            }).collect();
            leaves.add(&Mesh::sweep(&l, &[[-0.030, -0.0032], [0.030, -0.0032], [0.030, 0.0032], [-0.030, 0.0032]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
        }
        for x in [-0.66f32, 0.66] {
            leaves.add(&rod(c(rx + x, ly - 0.034, hub + 0.055), c(rx + x, ly + 0.034, hub + 0.055), 0.020));
        }
        b.lump("leaf spring ~", leaves.with(&boxed(c(rx, ly, hub - 0.100), [0.045, 0.008, 0.055], 0.004)), Finish::Iron, 17.0, "rear axle");
        for x in [-0.66f32, 0.66] {
            b.bolt("leaf spring ~", "rear rail ~", c(rx + x, ry + 0.045, hub + 0.065), 28.0);
        }
        let (d0, d1) = (r + Vec3::new(ry - 0.02, -0.050, -0.07), r + Vec3::new(ry - 0.10, 0.225, 0.075));
        b.inner("rear damper ~", rod(d0, d0.lerp(d1, 0.6), 0.024).with(&rod(d0, d1, 0.008)), Finish::Black, 1.8, "rear axle");
        b.inner("rear brake ~", turned(r + Vec3::X * (half - 0.085), Vec3::X, &[[0.0, 0.0], [0.0, 0.130], [0.012, 0.135], [0.065, 0.131], [0.070, 0.118], [0.072, 0.0]], 64), Finish::Iron, 12.0, "rear axle");
    }

    pub fn mounts(&self, b: &mut Bench) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (ax, w, fl, ry) = (f.axle, self.wall, self.floor, self.rails);
        b.bolt("engine block", "front crossmember", c(ax + 0.03, 0.14, fl + 0.050), 18.0);
        b.bolt_once("gearbox", "gearbox crossmember", c(w + 0.32, 0.0, fl + 0.055), 14.0);
        b.bolt("gearbox crossmember", "front torque box ~", c(w + 0.31, ry + 0.03, fl), 14.0);
    }

    /// Two lines of exhaust.
    pub fn exhausts(&self, b: &mut Bench, set: f32) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (ax, rx, w, fl, hub) = (f.axle, f.rear, self.wall, self.floor, self.tyre.hub);
        b.stage = 3;
        for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
            let lump = format!("exhaust {n}");
            let (y, z) = (0.285 * s, fl - 0.028);
            b.lump(&format!("silencer {n}"), silencer(c(self.post - 0.42, y, z), c(self.post + 0.16, y, z), 0.080, 0.038), Finish::Steel, 7.0, &lump);
            b.lump(&format!("exhaust pipe {n}"), Mesh::tube(&path(&[c(ax + set + 0.33, 0.22 * s, fl + 0.13), c(w - 0.02, 0.25 * s, fl - 0.005), c(w + 0.30, y, z - 0.020), c(self.post - 0.40, y, z)], 0.012), 0.027, 18), Finish::Steel, 3.8, &lump);
            let e = self.tail_pipe();
            b.lump(&format!("tail pipe {n}"), Mesh::tube(&path(&[c(self.post + 0.15, y, z), c(rx - 0.38, y, fl + 0.06), c(rx - 0.10, y * 1.02, hub + 0.120), c(rx + 0.14, y * 1.05, hub + 0.120), c(rx + 0.40, y * 1.3, hub - 0.010), c(self.back - 0.10, e[1] * s, e[2])], 0.012), 0.025, 18), Finish::Steel, 3.6, &lump);
            b.lump(&format!("exhaust tip {n}"), tip(&[c(self.back - 0.12, e[1] * s, e[2]), c(self.back, e[1] * s, e[2] - 0.004), c(e[0], e[1] * s, e[2] - 0.012)], 0.030), Finish::Chrome, 0.8, &lump);
        }
        for x in [-0.36f32, 0.10] {
            b.bolt("silencer ~", if x < 0.0 { "front floor" } else { "rear floor" }, c(self.post + x, 0.285, fl), 3.0);
        }
        b.bolt("tail pipe ~", "rear crossmember", c(rx + 0.52, 0.40, self.boot - 0.09), 2.0);
    }

    pub fn tank(&self, b: &mut Bench) {
        let f = self.form;
        let c = |x: f32, y: f32, z: f32| f.c(x, y, z);
        let (rx, ry) = (f.rear, self.rails);
        b.stage = 3;
        let (tx, tz) = ((rx + 0.70).min(self.back - 0.300), self.boot - 0.108);
        b.lump("fuel tank", boxed(c(tx, 0.0, tz), [ry - 0.075, 0.062, 0.21], 0.03).with(&Mesh::tube(&path(&[c(tx + 0.18, 0.0, tz + 0.02), c(self.back - 0.10, 0.0, self.boot - 0.02), c(self.back - 0.03, 0.0, self.boot + 0.06)], 0.015), 0.022, 16)), Finish::Black, 48.0, "fuel tank");
        for x in [-0.08, 0.14] {
            b.bolt("fuel tank", "boot floor", c(tx + x, 0.20, self.boot - 0.035), 7.0);
        }
    }

    fn tail_pipe(&self) -> [f32; 3] {
        [self.back + 0.05, self.rails + 0.10, self.boot - 0.13]
    }
}

/// Shafts from the gearbox out to the hubs.
pub(crate) fn half_shafts(b: &mut Bench, inner: Vec3, hub: Vec3) {
    let boot = [[0.0, 0.048], [0.05, 0.048], [0.07, 0.034], [0.085, 0.036], [0.10, 0.026], [0.115, 0.027], [0.13, 0.017], [0.13, 0.0]];
    let d = (hub - inner).normalize();
    b.inner("drive shaft ~", rod(inner, hub, 0.015).with(&turned(inner, d, &boot, 28)).with(&turned(hub, -d, &boot, 28)), Finish::Black, 6.5, "engine");
}

/// Ring gear, gears and side covers behind a mid engine, from `bell` rearward.
pub(crate) fn transaxle(b: &mut Bench, bell: Vec3, dir: f32, long: f32, kg: f32) {
    let d = -Vec3::Z * dir;
    let mut m = turned(bell, d, &[[0.0, 0.0], [0.0, 0.172], [0.05, 0.168], [0.13, 0.115], [0.16, 0.110], [0.30, 0.118], [0.36, 0.100], [long - 0.05, 0.084], [long, 0.070], [long + 0.005, 0.0]], 44);
    m.add(&turned(bell + d * 0.235 - Vec3::X * 0.150 - Vec3::Y * 0.02, Vec3::X, &[[0.0, 0.050], [0.05, 0.105], [0.25, 0.105], [0.30, 0.050]], 40));
    for i in 0..9 {
        let x = 0.17 + (long - 0.24) * i as f32 / 8.0;
        m.add(&boxed(bell + d * x, [0.090, 0.090, 0.0035], 0.003));
    }
    b.lump("gearbox", m, Finish::Alloy, kg, "engine");
}

/// A light vee-six with a crank at `o`, its flywheel end toward `back` (1 rearward, -1 forward).
pub(crate) fn vee_six(b: &mut Bench, o: Vec3, back: f32) {
    let p = |x: f32, y: f32, d: f32| o + Vec3::new(x, y, -d * back);
    let k = Finish::Alloy;
    b.lump("engine block", boxed(p(0.0, 0.055, 0.0), [0.125, 0.135, 0.215], 0.025).with(&boxed(p(0.0, -0.115, 0.01), [0.135, 0.055, 0.205], 0.03)), k, 78.0, "engine");
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let q = Quat::from_rotation_z(-s * PI * 0.25);
        let on = |a: f32, u: f32, d: f32| p(0.0, 0.03, d) + q * Vec3::new(a, u, 0.0);
        b.lump(&format!("cylinder head {n}"), boxed(Vec3::ZERO, [0.090, 0.055, 0.215], 0.012).turned(q).moved(on(0.0, 0.205, s * 0.012)), k, 14.0, "engine");
        let mut cover = boxed(Vec3::ZERO, [0.078, 0.034, 0.210], 0.022);
        for i in 0..7 {
            cover.add(&boxed(Vec3::new(-0.054 + 0.018 * i as f32, 0.034, 0.0), [0.0025, 0.004, 0.180], 0.002));
        }
        b.lump(&format!("rocker cover {n}"), cover.turned(q).moved(on(0.0, 0.290, s * 0.012)), Finish::Silver, 2.4, "engine");
        let mut ex = Mesh::default();
        for i in 0..3 {
            let d = -0.145 + 0.145 * i as f32;
            ex.add(&Mesh::tube(&path(&[on(s * 0.085, 0.190, d), on(s * 0.140, 0.165, d), on(s * 0.155, 0.10, d + 0.02)], 0.008), 0.020, 16));
        }
        ex.add(&Mesh::tube(&path(&[on(s * 0.155, 0.10, -0.16), on(s * 0.155, 0.10, 0.12), on(s * 0.11, -0.01, 0.23)], 0.01), 0.026, 18));
        b.lump(&format!("exhaust manifold {n}"), ex, Finish::Iron, 6.0, "engine");
        // plug leads
        let mut leads = Mesh::default();
        for i in 0..3 {
            let d = -0.145 + 0.145 * i as f32;
            leads.add(&Mesh::tube(&path(&[on(s * 0.080, 0.225, d + 0.03), on(s * 0.115, 0.29, d * 0.8), on(s * 0.02, 0.375, d * 0.4 - 0.12), p(0.045 * s, 0.31, -0.20)], 0.012), 0.0038, 8));
        }
        b.inner(&format!("plug leads {n}"), leads, Finish::Black, 0.3, "engine");
    }
    let mut inlet = boxed(p(0.0, 0.340, 0.02), [0.075, 0.032, 0.135], 0.02);
    for i in 0..3 {
        for s in [1.0f32, -1.0] {
            let d = -0.125 + 0.145 * i as f32;
            inlet.add(&Mesh::tube(&path(&[p(0.05 * s, 0.340, d), p(0.125 * s, 0.335, d), p(0.155 * s, 0.265, d), p(0.120 * s, 0.205, d)], 0.008), 0.021, 18));
        }
    }
    b.lump("inlet manifold", inlet, k, 9.0, "engine");
    let mut fuel = turned(p(0.115, 0.385, -0.16), Vec3::Y, &[[0.0, 0.0], [0.0, 0.052], [0.045, 0.052], [0.055, 0.036], [0.075, 0.036], [0.080, 0.0]], 32);
    for i in 0..6 {
        let (sn, cs) = (i as f32 * TAU / 6.0).sin_cos();
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        fuel.add(&Mesh::tube(&path(&[p(0.115 + 0.022 * cs, 0.465, -0.16 + 0.022 * sn), p(0.08, 0.50, -0.06), p(0.120 * side, 0.36, -0.125 + 0.145 * (i / 2) as f32)], 0.01), 0.0028, 6));
    }
    b.inner("fuel distributor", fuel, Finish::Steel, 3.5, "engine");
    b.lump("air box", boxed(p(-0.115, 0.415, -0.12), [0.110, 0.050, 0.105], 0.02).with(&Mesh::tube(&path(&[p(-0.10, 0.415, -0.03), p(-0.05, 0.40, 0.04), p(0.0, 0.372, 0.05)], 0.01), 0.034, 20)), Finish::Black, 3.0, "engine");
    let nose = |x: f32, y: f32, r: f32| turned(p(x, y, -0.225), Vec3::Z * back, &[[0.0, 0.0], [0.0, r], [0.012, r], [0.016, r * 0.9], [0.030, r * 0.9], [0.034, r], [0.044, r], [0.044, 0.0]], 40);
    b.inner("pulleys", nose(0.0, 0.0, 0.075).with(&nose(0.0, 0.20, 0.060)).with(&nose(-0.20, 0.10, 0.035)).with(&nose(0.19, 0.09, 0.055)), Finish::Steel, 5.0, "engine");
    let hull = |k: &[[f32; 3]]| {
        let mut v: Vec<Vec3> = vec![];
        let mid = k.iter().fold(Vec2::ZERO, |m, q| m + Vec2::new(q[0], q[1])) / k.len() as f32;
        for i in 0..120 {
            let e = Vec2::from_angle(i as f32 / 120.0 * TAU);
            let q = k.iter().map(|q| (Vec2::new(q[0], q[1]) - mid).dot(e) + q[2]).fold(f32::MIN, f32::max);
            v.push(p(mid.x + e.x * q, mid.y + e.y * q, -0.252));
        }
        Mesh::sweep(&v, &ellipse(0.0045, 0.006, 8), true, true, |_| Vec3::Z, |_| 1.0)
    };
    b.inner("belts", hull(&[[0.0, 0.0, 0.072], [0.0, 0.20, 0.057]]), Finish::Rubber, 0.4, "engine");
    b.lump("alternator", turned(p(-0.20, 0.10, -0.215), -Vec3::Z * back, &[[0.0, 0.0], [0.0, 0.060], [0.13, 0.060], [0.14, 0.0]], 32), k, 5.5, "engine");
    b.lump("cooling compressor", turned(p(0.19, 0.09, -0.215), -Vec3::Z * back, &[[0.0, 0.0], [0.0, 0.058], [0.16, 0.058], [0.17, 0.0]], 32), Finish::Black, 7.0, "engine");
    b.inner("oil filter", turned(p(0.135, -0.05, 0.06), Vec3::X, &[[0.0, 0.0], [0.0, 0.042], [0.085, 0.042], [0.092, 0.034], [0.092, 0.0]], 32), Finish::Red, 0.8, "engine");
}
