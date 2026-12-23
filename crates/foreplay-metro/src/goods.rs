// SPDX-License-Identifier: MPL-2.0
//! What the shops sell: goods for the window, the shelves and the room of every trade.
//!
//! A shop's room is seen from the street: x along the front, y up, the street towards +z.

use crate::letters::{cut, width};
use crate::works::{Coat, Finish as F, Works, coat, extrude, luck, moved, sheet};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, tube};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Trade {
    Lamps,
    Tools,
    Noodles,
    Books,
    Tailor,
    Flowers,
    Oysters,
    Printer,
    Records,
    Shoes,
    Cafe,
    Pianos,
    Bakery,
    Art,
    Bicycles,
    Bar,
}

/// Every shop there is: what its sign says and what it sells.
pub const SHOPS: [(&str, Trade); 16] = [
    ("HARBOR LAMP CO", Trade::Lamps),
    ("HARDWARE & TOOLS", Trade::Tools),
    ("NOODLES", Trade::Noodles),
    ("SECOND STORY BOOKS", Trade::Books),
    ("TAILOR", Trade::Tailor),
    ("FLOWERS", Trade::Flowers),
    ("OYSTER HOUSE", Trade::Oysters),
    ("LETTERPRESS", Trade::Printer),
    ("RECORDS", Trade::Records),
    ("SHOE REPAIR", Trade::Shoes),
    ("CAFE LUNA", Trade::Cafe),
    ("PIANO WORKSHOP", Trade::Pianos),
    ("BAKERY", Trade::Bakery),
    ("ART SUPPLIES", Trade::Art),
    ("BICYCLES", Trade::Bicycles),
    ("THE GREEN DOOR", Trade::Bar),
];

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn yaw(a: f64) -> DMat3 {
    DMat3::from_rotation_y(a)
}
fn one_of<T: Copy>(list: &[T], t: f64) -> T {
    list[((t * list.len() as f64) as usize).min(list.len() - 1)]
}

/// Turned on a lathe, standing on the origin.
fn turned(line: &[(f64, f64)], sides: usize) -> PieceMesh {
    lathe(&line.iter().map(|q| p2(q.0, q.1)).collect::<Vec<_>>(), DVec3::ZERO, sides)
}

/// Puts goods down; equal shapes are kept once by name.
struct Stock<'a> {
    w: &'a mut Works,
    kept: Vec<(u32, u32)>,
    seed: u32,
    n: u32,
}

impl Stock<'_> {
    fn r(&mut self) -> f64 {
        self.n += 1;
        luck(self.seed, 7000 + self.n)
    }
    fn put(&mut self, key: u32, make: impl FnOnce() -> PieceMesh, c: Coat, at: DVec3, turn: DMat3) {
        let id = if let Some(k) = self.kept.iter().find(|k| k.0 == key) {
            k.1
        } else {
            let id = self.w.shape(make(), c.finish);
            self.kept.push((key, id));
            id
        };
        self.w.put(id, c, at, turn);
    }
    fn block(&mut self, at: DVec3, size: DVec3, c: Coat, a: f64) {
        self.w.block_turned(at + DVec3::Y * size.y * 0.5, size, 0.003, c, yaw(a));
    }

    // ---- single goods, each standing at a point ----

    fn table_lamp(&mut self, at: DVec3, lit: bool) {
        let brass = coat(F::Polished, 0.72, 0.52, 0.24);
        let kind = (self.r() * 2.99) as u32;
        let base = one_of(&[brass, coat(F::Enamel, 0.05, 0.16, 0.12), coat(F::Enamel, 0.10, 0.13, 0.30)], self.r());
        self.put(10 + kind, || match kind {
            0 => turned(&[(0.0, 0.0), (0.085, 0.0), (0.085, 0.012), (0.03, 0.03), (0.012, 0.06), (0.012, 0.24), (0.026, 0.26), (0.010, 0.28), (0.010, 0.36)], 28),
            1 => turned(&[(0.0, 0.0), (0.06, 0.0), (0.065, 0.015), (0.045, 0.03), (0.095, 0.11), (0.085, 0.18), (0.03, 0.25), (0.012, 0.28), (0.012, 0.36)], 28),
            _ => turned(&[(0.0, 0.0), (0.075, 0.0), (0.075, 0.02), (0.055, 0.028), (0.050, 0.23), (0.062, 0.24), (0.02, 0.26), (0.010, 0.36)], 28),
        }, base, at, DMat3::IDENTITY);
        let shade = if lit { coat(F::Lamp, 3.4, 2.3, 1.15) } else { coat(F::Cloth, 0.66, 0.58, 0.42) };
        self.put(14, || turned(&[(0.150, 0.0), (0.152, 0.0), (0.095, 0.17), (0.093, 0.17), (0.150, 0.0)], 32), shade, at + v(0.0, 0.31, 0.0), DMat3::IDENTITY);
    }

    fn ship_lantern(&mut self, at: DVec3) {
        let brass = coat(F::Polished, 0.70, 0.48, 0.20);
        self.put(15, || {
            let mut m = turned(&[(0.0, 0.0), (0.078, 0.0), (0.082, 0.02), (0.070, 0.035), (0.0, 0.036)], 24);
            join(&mut m, &moved(turned(&[(0.0, 0.0), (0.074, 0.0), (0.078, 0.02), (0.035, 0.065), (0.035, 0.085), (0.0, 0.09)], 24), DMat3::IDENTITY, v(0.0, 0.19, 0.0)));
            for k in 0..4 {
                let a = f64::from(k) * FRAC_PI_2 + 0.4;
                join(&mut m, &tube(&[v(a.sin() * 0.072, 0.03, a.cos() * 0.072), v(a.sin() * 0.072, 0.195, a.cos() * 0.072)], 0.004, 8));
            }
            for y in [0.09, 0.145] {
                let ring: Vec<DVec3> = (0..=28).map(|i| { let a = f64::from(i) / 28.0 * TAU; v(a.sin() * 0.073, y, a.cos() * 0.073) }).collect();
                join(&mut m, &tube(&ring, 0.003, 6));
            }
            let bow: Vec<DVec3> = (0..=16).map(|i| { let a = f64::from(i) / 16.0 * PI; v(a.cos() * 0.075, 0.24 + a.sin() * 0.10, 0.0) }).collect();
            join(&mut m, &tube(&bow, 0.0035, 8));
            m
        }, brass, at, DMat3::IDENTITY);
        self.put(16, || turned(&[(0.050, 0.036), (0.060, 0.08), (0.060, 0.15), (0.045, 0.19)], 24), coat(F::Glass, 0.96, 0.97, 0.95), at, DMat3::IDENTITY);
        self.put(17, || turned(&[(0.0, 0.05), (0.013, 0.06), (0.017, 0.085), (0.008, 0.125), (0.0, 0.14)], 12), coat(F::Lamp, 9.0, 5.2, 2.0), at, DMat3::IDENTITY);
    }

    fn tin(&mut self, at: DVec3, big: bool, c: [f32; 3]) {
        let (r, h) = if big { (0.085, 0.19) } else { (0.038, 0.11) };
        let lid = coat(F::Polished, 0.66, 0.66, 0.65);
        self.put(20 + u32::from(big), || turned(&[(0.0, 0.0), (r, 0.0), (r + 0.002, 0.004), (r, 0.008), (r, h - 0.008), (r + 0.002, h - 0.004), (r, h), (r - 0.006, h), (r - 0.007, h - 0.005), (0.0, h - 0.005)], 28), lid, at, DMat3::IDENTITY);
        self.put(22 + u32::from(big), || turned(&[(r + 0.0012, 0.014), (r + 0.0012, h - 0.014)], 28), coat(F::Print, c[0], c[1], c[2]), at, DMat3::IDENTITY);
    }

    fn bottle(&mut self, at: DVec3, c: Coat) {
        let k = (self.r() * 2.99) as u32;
        self.put(24 + k, || match k {
            0 => turned(&[(0.0, 0.0), (0.036, 0.0), (0.038, 0.006), (0.038, 0.19), (0.030, 0.215), (0.0145, 0.24), (0.0135, 0.30), (0.0165, 0.302), (0.0165, 0.3175), (0.0, 0.32)], 20),
            1 => turned(&[(0.0, 0.0), (0.044, 0.0), (0.046, 0.006), (0.044, 0.15), (0.018, 0.21), (0.0140, 0.29), (0.0165, 0.30), (0.0, 0.31)], 20),
            _ => turned(&[(0.0, 0.0), (0.040, 0.0), (0.042, 0.005), (0.042, 0.165), (0.018, 0.180), (0.0155, 0.235), (0.021, 0.237), (0.021, 0.265), (0.0, 0.266)], 20),
        }, c, at, DMat3::IDENTITY);
        let label = one_of(&[[0.78, 0.74, 0.62], [0.10, 0.10, 0.10], [0.50, 0.09, 0.06], [0.72, 0.56, 0.18]], self.r());
        self.put(28 + k, || turned(&[(0.0467, 0.04), (0.0467, 0.115)].map(|q| if k == 0 { (0.0387, q.1 + 0.03) } else if k == 2 { (0.0427, q.1) } else { q }), 20), coat(F::Print, label[0], label[1], label[2]), at, DMat3::IDENTITY);
    }

    fn plate(&mut self, at: DVec3, many: u32) {
        for i in 0..many {
            self.put(32, || turned(&[(0.0, 0.004), (0.055, 0.004), (0.058, 0.0), (0.065, 0.004), (0.125, 0.020), (0.126, 0.023), (0.068, 0.009), (0.0, 0.008)], 36), coat(F::Enamel, 0.80, 0.80, 0.76), at + v(0.0, 0.0065 * f64::from(i), 0.0), DMat3::IDENTITY);
        }
    }

    fn bowl(&mut self, at: DVec3) {
        let c = one_of(&[[0.76, 0.76, 0.72], [0.06, 0.12, 0.30], [0.42, 0.06, 0.04]], self.r());
        self.put(33, || turned(&[(0.0, 0.008), (0.035, 0.008), (0.036, 0.0), (0.042, 0.0), (0.044, 0.012), (0.085, 0.045), (0.100, 0.080), (0.098, 0.081), (0.080, 0.048), (0.0, 0.020)], 36), coat(F::Enamel, c[0], c[1], c[2]), at, DMat3::IDENTITY);
    }

    fn cup(&mut self, at: DVec3) {
        let a = self.r() * TAU;
        self.put(34, || {
            let mut m = turned(&[(0.0, 0.004), (0.072, 0.010), (0.073, 0.013), (0.030, 0.008), (0.0, 0.008)], 28);
            join(&mut m, &moved(turned(&[(0.0, 0.004), (0.020, 0.0), (0.024, 0.004), (0.040, 0.035), (0.042, 0.062), (0.039, 0.062), (0.036, 0.034), (0.0, 0.010)], 24), DMat3::IDENTITY, v(0.0, 0.009, 0.0)));
            let ear: Vec<DVec3> = (0..=10).map(|i| { let q = f64::from(i) / 10.0 * PI; v(0.038 + 0.020 * q.sin(), 0.044 + 0.017 * q.cos(), 0.0) }).collect();
            join(&mut m, &tube(&ear, 0.0035, 8));
            m
        }, coat(F::Enamel, 0.80, 0.78, 0.72), at, yaw(a));
    }

    fn basket(&mut self, at: DVec3, long: f64) {
        // woven: rods in waves round upright stakes
        let c = coat(F::Wood, 0.50, 0.33, 0.16);
        self.put(36 + (long * 10.0) as u32, || {
            let mut m = PieceMesh::default();
            for l in 0..9 {
                let y = 0.008 + f64::from(l) * 0.013;
                let ring: Vec<DVec3> = (0..=72).map(|i| {
                    let a = f64::from(i) / 72.0 * TAU;
                    let out = 1.0 + 0.16 * y / 0.12 + 0.016 * (a * 18.0 + f64::from(l) * PI).cos();
                    v(a.cos() * long * 0.5 * out, y, a.sin() * 0.15 * out)
                }).collect();
                join(&mut m, &tube(&ring, 0.0062, 6));
            }
            join(&mut m, &sheet(16, 2, |u, t| { let a = u * TAU; v(a.cos() * long * 0.49 * t, 0.008, a.sin() * 0.147 * t) }));
            m
        }, c, at, DMat3::IDENTITY);
    }

    fn loaf(&mut self, at: DVec3, long: f64, a: f64) {
        let q = 0.85 + 0.3 * self.r() as f32;
        let c = coat(F::Cloth, 0.50 * q, 0.26 * q, 0.095 * q);
        let fat = if long > 0.4 { 0.036 } else { 0.062 };
        self.put(50 + (long * 20.0) as u32, || {
            let mut m = sheet(28, 20, |u, t| {
                let e = (1.0 - (2.0 * u - 1.0).abs().powf(2.6)).max(0.0).sqrt();
                let a = t * TAU;
                // cuts the baker made, opened in the oven
                let slash = 0.13 * ((u * (long / 0.085).max(3.0) + 0.12 * a.cos()) * TAU).sin().max(0.0).powi(4) * a.sin().max(0.0);
                let r = fat * e * (1.0 - slash);
                v((u - 0.5) * long, (fat * 0.78 + r * a.sin() * if a.sin() < 0.0 { 0.55 } else { 0.95 }).max(0.0), -r * a.cos() * 1.15)
            });
            m.vertices.iter_mut().for_each(|q| q.edge = 0.3);
            m
        }, c, at, yaw(a));
    }

    fn cake(&mut self, at: DVec3) {
        let stand = coat(F::Enamel, 0.78, 0.80, 0.78);
        self.put(60, || turned(&[(0.0, 0.0), (0.07, 0.0), (0.072, 0.008), (0.02, 0.025), (0.018, 0.09), (0.04, 0.105), (0.155, 0.112), (0.156, 0.120), (0.0, 0.120)], 40), stand, at, DMat3::IDENTITY);
        let c = one_of(&[[0.16, 0.065, 0.03], [0.80, 0.70, 0.52], [0.66, 0.22, 0.24], [0.74, 0.66, 0.30]], self.r());
        let c = coat(F::Moulded, c[0], c[1], c[2]);
        self.put(61, || turned(&[(0.0, 0.0), (0.122, 0.0), (0.125, 0.01), (0.123, 0.035), (0.126, 0.04), (0.124, 0.080), (0.112, 0.092), (0.0, 0.094)], 40), c, at + v(0.0, 0.121, 0.0), DMat3::IDENTITY);
        for i in 0..10 {
            let a = f64::from(i) / 10.0 * TAU;
            self.put(62, || turned(&[(0.0, 0.0), (0.014, 0.0), (0.016, 0.006), (0.011, 0.014), (0.0, 0.020)], 10), coat(F::Enamel, 0.55, 0.03, 0.04), at + v(a.sin() * 0.095, 0.213, a.cos() * 0.095), DMat3::IDENTITY);
        }
    }

    fn shoe(&mut self, at: DVec3, a: f64, boot: bool) {
        let c = one_of(&[[0.022, 0.018, 0.016], [0.13, 0.045, 0.018], [0.24, 0.11, 0.045], [0.10, 0.012, 0.014]], self.r());
        for side in [-1.0, 1.0] {
            let at = at + yaw(a) * v(side * 0.055, 0.0, 0.0);
            let key = 64 + u32::from(boot) * 2 + u32::from(side > 0.0);
            self.put(key, || sheet(26, 28, |u, t| {
                // rings from the toe back to the heel and up the leg
                let a = t * TAU;
                let top = if boot { 0.21 } else { 0.082 };
                if u < 0.62 {
                    let q = u / 0.62;
                    let half = 0.044 * (1.0 - (1.0 - (q * 2.1).min(1.0)).powi(2)).max(0.0).sqrt() - 0.010 * (q - 0.55).max(0.0) / 0.45;
                    let high = 0.026 * (1.0 - (1.0 - (q * 3.0).min(1.0)).powi(2)).max(0.0).sqrt() + 0.050 * q * q;
                    v(half * a.cos() + side * 0.008 * (1.0 - q), 0.022 + high * (0.5 + 0.5 * a.sin()), 0.15 - 0.19 * q)
                } else {
                    let q = (u - 0.62) / 0.38;
                    let lean = (1.0 - q).powi(2);
                    v((0.034 + 0.004 * q) * a.cos(), 0.030 + (top - 0.03) * q + 0.046 * lean * (0.5 + 0.5 * a.sin()), -0.095 + (0.055 + 0.012 * q) * (-a.sin()) * (1.0 - 0.25 * lean) + 0.020 * lean)
                }
            }), coat(F::Enamel, c[0], c[1], c[2]), at, yaw(a));
            self.put(70, || {
                let line: Vec<DVec2> = (0..=36).map(|i| { let q = f64::from(i) / 36.0 * TAU; p2(q.cos() * (0.040 + 0.006 * q.sin()), q.sin() * 0.150 + 0.004) }).collect();
                let mut m = moved(crate::works::pierced(&line[..36], &[], 0.0, 0.007), DMat3::from_rotation_x(-FRAC_PI_2), v(0.0, 0.016, 0.0));
                join(&mut m, &foreplay_polyamour::building_trim::soft_box(v(-0.030, 0.0, -0.148), v(0.030, 0.018, -0.080), 0.004));
                for v in &mut m.vertices {
                    v.pos[2] -= 0.004;
                }
                m
            }, coat(F::Rubber, 0.035, 0.026, 0.018), at, yaw(a));
        }
    }

    /// Bunch in a zinc bucket.
    fn flowers(&mut self, at: DVec3) {
        self.put(72, || turned(&[(0.0, 0.004), (0.095, 0.0), (0.097, 0.004), (0.125, 0.27), (0.131, 0.273), (0.131, 0.281), (0.122, 0.281), (0.094, 0.02), (0.0, 0.02)], 32), coat(F::Stainless, 0.50, 0.52, 0.53), at, DMat3::IDENTITY);
        let c = one_of(&[[0.72, 0.04, 0.05], [0.85, 0.46, 0.05], [0.80, 0.70, 0.62], [0.55, 0.10, 0.42], [0.86, 0.68, 0.06], [0.78, 0.26, 0.34], [0.22, 0.16, 0.56]], self.r());
        let kind = (self.r() * 1.99) as u32;
        for i in 0..22 {
            let (a, q) = (f64::from(i) * 2.399, (f64::from(i) / 22.0).sqrt());
            let high = 0.60 - 0.14 * q * q + 0.06 * self.r();
            let foot = at + v(a.sin() * 0.05 * q, 0.10, a.cos() * 0.05 * q);
            let head = at + v(a.sin() * 0.21 * q, high, a.cos() * 0.21 * q);
            let lean = DMat3::from_axis_angle(v(a.cos(), 0.0, -a.sin()), 0.75 * q);
            self.w.add(tube(&[foot, foot.lerp(head, 0.6) + v(0.0, 0.02, 0.0), head], 0.0022, 5), coat(F::Leaf, 0.07, 0.17, 0.03));
            let shade = 0.8 + 0.4 * self.r() as f32;
            let petals = coat(F::Leaf, c[0] * shade, c[1] * shade, c[2] * shade);
            self.put(73 + kind, || {
                let mut m = PieceMesh::default();
                let rows: &[(u32, f64, f64)] = if kind == 0 { &[(5, 0.030, 0.45), (6, 0.027, 0.85), (5, 0.021, 1.15), (4, 0.014, 1.35)] } else { &[(13, 0.036, 0.25), (9, 0.022, 0.6)] };
                for (row, &(n, long, up)) in rows.iter().enumerate() {
                    for k in 0..n {
                        let a = (f64::from(k) + 0.4 * row as f64) / f64::from(n) * TAU;
                        let wide = if kind == 0 { long * 0.85 } else { long * 0.28 };
                        join(&mut m, &moved(sheet(4, 5, |u, t| {
                            let s = (2.0 * u - 1.0) * wide * (PI * (0.12 + 0.80 * t)).sin();
                            let bend = up + if kind == 0 { -0.5 * t } else { 0.2 * t };
                            v(s, long * t * bend.sin() + s * s * 9.0, 0.003 + long * t * bend.cos())
                        }), yaw(a), DVec3::ZERO));
                    }
                }
                m
            }, petals, head, lean);
            if kind == 1 {
                self.put(75, || turned(&[(0.0, 0.0), (0.010, 0.002), (0.009, 0.009), (0.0, 0.012)], 12), coat(F::Cloth, 0.38, 0.22, 0.03), head, lean);
            }
            if i % 3 == 0 {
                self.put(76, || sheet(3, 8, |u, t| { let s = (2.0 * u - 1.0) * 0.022 * (PI * t.powf(0.8)).sin(); v(s, 0.13 * t - 0.04 * t * t, 0.12 * t + s.abs() * 0.3) }), coat(F::Leaf, 0.06, 0.16, 0.035), foot.lerp(head, 0.62), yaw(a));
            }
        }
    }

    fn cloth_roll(&mut self, at: DVec3, long: f64, turn: DMat3) {
        let c = one_of(&[[0.035, 0.045, 0.09], [0.10, 0.10, 0.11], [0.26, 0.22, 0.17], [0.16, 0.05, 0.05], [0.06, 0.10, 0.07], [0.40, 0.37, 0.30]], self.r());
        self.put(80 + (long * 10.0) as u32, || extrude(&(0..=64).map(|i| {
            // wound cloth: a spiral edge shows at the ends
            let a = f64::from(i) / 64.0 * TAU;
            let r = 0.060 + 0.004 * f64::from(i % 64) / 64.0;
            p2(r * a.sin(), 0.063 + r * a.cos())
        }).collect::<Vec<_>>(), -long * 0.5, long * 0.5), coat(F::Cloth, c[0], c[1], c[2]), at, turn);
    }

    /// Tailor's form on a stand, with a jacket on it.
    fn dress_form(&mut self, at: DVec3, a: f64) {
        let c = one_of(&[[0.030, 0.036, 0.07], [0.09, 0.09, 0.10], [0.17, 0.12, 0.075]], self.r());
        let wood = coat(F::Wood, 0.20, 0.09, 0.035);
        self.put(90, || turned(&[(0.0, 0.0), (0.15, 0.0), (0.15, 0.02), (0.04, 0.05), (0.02, 0.08), (0.018, 0.66)], 28), wood, at, DMat3::IDENTITY);
        let ring = |y: f64| {
            // half width, half depth, how far the middle leans forward
            let k = [(0.62, 0.225, 0.150, 0.0), (0.75, 0.215, 0.145, 0.0), (0.95, 0.185, 0.125, 0.0), (1.15, 0.205, 0.140, 0.006), (1.32, 0.232, 0.130, 0.004), (1.42, 0.215, 0.095, -0.012), (1.47, 0.110, 0.070, -0.018), (1.50, 0.062, 0.062, -0.018), (1.56, 0.056, 0.058, -0.012)];
            let i = k.iter().rposition(|q| q.0 <= y).unwrap_or(0).min(k.len() - 2);
            let t = ((y - k[i].0) / (k[i + 1].0 - k[i].0)).clamp(0.0, 1.0);
            let t = t * t * (3.0 - 2.0 * t);
            (k[i].1 + (k[i + 1].1 - k[i].1) * t, k[i].2 + (k[i + 1].2 - k[i].2) * t, k[i].3 + (k[i + 1].3 - k[i].3) * t)
        };
        self.put(91, || sheet(40, 40, |u, t| {
            let (y, a) = (0.62 + 0.94 * t, u * TAU);
            let (w, d, f) = ring(y);
            v(w * a.sin(), y, f - d * a.cos())
        }), coat(F::Cloth, 0.52, 0.47, 0.37), at, yaw(a));
        self.put(92, || turned(&[(0.0, 1.60), (0.02, 1.595), (0.055, 1.565), (0.056, 1.556)], 20), wood, at, yaw(a));
        // jacket: open in front, skirts flaring, folds under the arm
        self.put(93, || {
            let mut m = sheet(60, 34, |u, t| {
                let y = 0.56 + 0.905 * t;
                let gap = 0.05 + 0.42 * ((t - 0.42) / 0.58).max(0.0).powf(0.8) + 0.30 * ((0.18 - t) / 0.18).max(0.0).powi(2);
                let a = PI + gap + (TAU - 2.0 * gap) * u;
                let (w, d, f) = ring(y.max(0.63));
                let out = 0.014 + 0.026 * (1.0 - t).powi(2) + 0.006 * (a * 7.0).sin() * (1.0 - t);
                v((w + out) * a.sin(), y, f - (d + out) * a.cos())
            });
            for s in [-1.0, 1.0] {
                // empty sleeves hang from the shoulders
                join(&mut m, &sheet(18, 24, |u, t| {
                    let a = u * TAU;
                    let r = 0.070 - 0.022 * t;
                    v(s * (0.225 + 0.075 * (t * 1.4).min(1.0)) + r * 0.72 * a.cos(), 1.405 - 0.60 * t + r * 0.5 * a.sin() * (1.0 - t).powi(3), 0.012 + 0.05 * t * t - r * a.sin() + 0.004 * (t * 40.0).sin() * a.sin())
                }));
                // lapels
                join(&mut m, &sheet(4, 14, |u, t| {
                    let y = 1.44 - 0.42 * t;
                    let (w, d, f) = ring(y);
                    let a = s * (0.10 + 0.40 * (1.0 - t) + u * 0.34 * (PI * (0.15 + 0.80 * (1.0 - t))).sin());
                    v((w + 0.026) * a.sin(), y, f + (d + 0.026) * a.cos())
                }));
            }
            m
        }, coat(F::Cloth, c[0], c[1], c[2]), at, yaw(a));
        for y in [0.90, 1.00] {
            let (_, d, f) = ring(y);
            self.put(94, || moved(turned(&[(0.0, 0.0), (0.011, 0.0), (0.011, 0.003), (0.0, 0.004)], 14), DMat3::from_rotation_x(FRAC_PI_2), DVec3::ZERO), coat(F::Enamel, 0.03, 0.02, 0.015), at + yaw(a) * v(0.025, y, f + d + 0.020), yaw(a));
        }
    }

    fn sleeve(&mut self, at: DVec3, lean: f64, a: f64) {
        let c = one_of(&[[0.70, 0.10, 0.06], [0.06, 0.18, 0.34], [0.78, 0.60, 0.12], [0.06, 0.06, 0.07], [0.74, 0.70, 0.60], [0.12, 0.30, 0.20], [0.48, 0.12, 0.34], [0.82, 0.38, 0.10]], self.r());
        let d = one_of(&[[0.88, 0.84, 0.72], [0.04, 0.04, 0.05], [0.85, 0.62, 0.10], [0.10, 0.20, 0.45]], self.r());
        let turn = yaw(a) * DMat3::from_rotation_x(-lean);
        let mid = at + turn * v(0.0, 0.158, 0.0);
        self.w.block_turned(mid, v(0.315, 0.315, 0.004), 0.0005, coat(F::Print, c[0], c[1], c[2]), turn);
        let ink = coat(F::Print, d[0], d[1], d[2]);
        let key = 100 + (self.r() * 3.99) as u32;
        self.put(key, || match key {
            100 => moved(turned(&[(0.0, 0.0), (0.105, 0.0), (0.105, 0.001), (0.0, 0.0012)], 48), DMat3::from_rotation_x(FRAC_PI_2), v(0.02, -0.02, 0.0022)),
            101 => { let mut m = PieceMesh::default(); for k in 0..6 { join(&mut m, &foreplay_polyamour::building_trim::soft_box(v(-0.15 + 0.052 * f64::from(k), -0.15, 0.002), v(-0.127 + 0.052 * f64::from(k), -0.04 + 0.03 * f64::from(k % 4), 0.003), 0.0003)); } m }
            102 => { let mut m = PieceMesh::default(); for k in 1..6 { let r = 0.025 * f64::from(k); join(&mut m, &moved(turned(&[(r, 0.0), (r, 0.001), (r + 0.011, 0.001), (r + 0.011, 0.0)], 48), DMat3::from_rotation_x(FRAC_PI_2), v(-0.03, 0.02, 0.0021))); } m }
            _ => sheet(20, 2, |u, t| v(-0.157 + 0.314 * u, -0.157 + t * (0.13 + 0.05 * (u * 7.0).sin()), 0.0026)),
        }, ink, mid, turn);
    }

    /// Easel with a painted canvas.
    fn easel(&mut self, at: DVec3, a: f64) {
        let t = yaw(a);
        let wood = coat(F::Wood, 0.46, 0.28, 0.13);
        for (p, q) in [(v(-0.28, 0.0, 0.10), v(-0.03, 1.45, -0.06)), (v(0.28, 0.0, 0.10), v(0.03, 1.45, -0.06)), (v(0.0, 0.0, -0.42), v(0.0, 1.38, -0.07)), (v(-0.30, 0.52, 0.07), v(0.30, 0.52, 0.07))] {
            self.w.beam(at + t * p, at + t * q, 0.030, 0.018, DVec3::Z, wood);
        }
        let turn = t * DMat3::from_rotation_x(-0.11);
        let (w, h) = (0.62, 0.48);
        let mid = at + t * v(0.0, 0.53 + h * 0.5, 0.055);
        self.w.block_turned(mid, v(w, h, 0.02), 0.002, coat(F::Cloth, 0.78, 0.76, 0.70), turn);
        // a harbour in five strokes: sky, hills, water, sun, sail
        let key = 110;
        for (k, c) in [[0.40, 0.55, 0.66], [0.12, 0.22, 0.17], [0.07, 0.22, 0.34]].into_iter().enumerate() {
            self.put(key + k as u32, || sheet(24, 2, |u, t| {
                let edge = |k: usize| match k { 0 => h * 0.46, 1 => 0.02 + 0.07 * (u * 5.0 + 0.6).sin() + 0.03 * (u * 13.0).sin(), 2 => -0.06, _ => -h * 0.46 };
                v((u - 0.5) * w * 0.95, edge(k + 1) + (edge(k) - edge(k + 1)) * t, 0.0112 + 0.0008 * k as f64)
            }), coat(F::Print, c[0], c[1], c[2]), mid, turn);
        }
        self.put(key + 4, || moved(turned(&[(0.0, 0.0), (0.030, 0.0), (0.0, 0.0008)], 24), DMat3::from_rotation_x(FRAC_PI_2), v(0.13, 0.13, 0.0135)), coat(F::Print, 0.88, 0.48, 0.12), mid, turn);
        self.put(key + 5, || crate::works::pierced(&[p2(-0.10, -0.12), p2(-0.03, -0.12), p2(-0.08, 0.02)], &[], 0.0135, 0.0142), coat(F::Print, 0.86, 0.82, 0.72), mid, turn);
    }

    fn brush_jar(&mut self, at: DVec3) {
        self.put(118, || turned(&[(0.0, 0.0), (0.040, 0.0), (0.042, 0.004), (0.042, 0.11), (0.039, 0.11), (0.038, 0.008), (0.0, 0.007)], 24), coat(F::Glass, 0.93, 0.96, 0.95), at, DMat3::IDENTITY);
        for k in 0..9 {
            let a = f64::from(k) * 2.4;
            let turn = yaw(a) * DMat3::from_rotation_x(0.16);
            let c = one_of(&[[0.55, 0.08, 0.05], [0.08, 0.10, 0.12], [0.48, 0.32, 0.14]], self.r());
            self.put(119, || turned(&[(0.0, 0.0), (0.0030, 0.0), (0.0042, 0.08), (0.0030, 0.19), (0.0, 0.19)], 8), coat(F::Enamel, c[0], c[1], c[2]), at + v(0.0, 0.01, 0.0), turn);
            self.put(120, || turned(&[(0.0036, 0.19), (0.0042, 0.215), (0.0070, 0.228), (0.0050, 0.250), (0.0, 0.262)], 8), coat(F::Cloth, 0.30, 0.18, 0.08), at + v(0.0, 0.01, 0.0), turn);
        }
    }

    /// Upright piano, its keys towards the street.
    fn piano(&mut self, at: DVec3, a: f64) {
        let t = yaw(a);
        let c = one_of(&[[0.012, 0.011, 0.011], [0.17, 0.060, 0.022], [0.10, 0.035, 0.015]], self.r());
        let case = coat(F::Lacquer, c[0], c[1], c[2]);
        let b = |s: &mut Self, lo: DVec3, hi: DVec3, c: Coat| s.w.block_turned(at + t * ((lo + hi) * 0.5), hi - lo, 0.005, c, t);
        b(self, v(-0.74, 0.06, -0.30), v(0.74, 1.20, -0.02), case);
        b(self, v(-0.77, 1.20, -0.32), v(0.77, 1.235, 0.02), case);
        for s in [-1.0, 1.0] {
            b(self, v(s * 0.725 - 0.022, 0.0, -0.30), v(s * 0.725 + 0.022, 0.74, 0.30), case);
            b(self, v(s * 0.725 - 0.026, 0.72, -0.02), v(s * 0.725 + 0.026, 0.80, 0.32), case);
        }
        b(self, v(-0.70, 0.58, -0.02), v(0.70, 0.655, 0.30), case);
        b(self, v(-0.66, 0.84, -0.02), v(0.66, 1.12, 0.004), case);
        for i in 0..52 {
            let x = -0.611 + 0.0235 * (f64::from(i) + 0.5);
            b(self, v(x - 0.0113, 0.655, 0.03), v(x + 0.0113, 0.678, 0.18), coat(F::Enamel, 0.80, 0.78, 0.70));
            if [0, 1, 3, 4, 5].contains(&((i + 5) % 7)) && i < 51 {
                b(self, v(x + 0.0118 - 0.006, 0.676, 0.03), v(x + 0.0118 + 0.006, 0.689, 0.125), coat(F::Lacquer, 0.010, 0.010, 0.010));
            }
        }
        for x in [-0.09, 0.0, 0.09] {
            b(self, v(x - 0.02, 0.05, -0.02), v(x + 0.02, 0.06, 0.09), coat(F::Polished, 0.72, 0.52, 0.22));
        }
        // the stool
        self.put(122, || turned(&[(0.0, 0.48), (0.16, 0.48), (0.17, 0.50), (0.165, 0.53), (0.0, 0.545)], 32), coat(F::Cloth, 0.22, 0.025, 0.025), at + t * v(0.05, 0.0, 0.62), t);
        self.put(123, || {
            let mut m = turned(&[(0.02, 0.18), (0.028, 0.25), (0.02, 0.48)], 14);
            for k in 0..3 { let a = f64::from(k) / 3.0 * TAU; join(&mut m, &tube(&[v(0.0, 0.26, 0.0), v(0.10 * a.sin(), 0.20, 0.10 * a.cos()), v(0.19 * a.sin(), 0.015, 0.19 * a.cos())], 0.013, 8)); }
            m
        }, coat(F::Wood, 0.13, 0.05, 0.02), at + t * v(0.05, 0.0, 0.62), t);
    }

    fn stool(&mut self, at: DVec3) {
        self.put(124, || {
            let mut m = turned(&[(0.0, 0.0), (0.19, 0.0), (0.19, 0.012), (0.03, 0.035), (0.024, 0.06), (0.024, 0.69), (0.10, 0.70), (0.0, 0.70)], 28);
            let ring: Vec<DVec3> = (0..=32).map(|i| { let a = f64::from(i) / 32.0 * TAU; v(a.sin() * 0.16, 0.24, a.cos() * 0.16) }).collect();
            join(&mut m, &tube(&ring, 0.009, 8));
            m
        }, coat(F::Polished, 0.68, 0.68, 0.67), at, DMat3::IDENTITY);
        self.put(125, || turned(&[(0.0, 0.70), (0.175, 0.70), (0.185, 0.72), (0.178, 0.755), (0.0, 0.77)], 32), coat(F::Moulded, 0.32, 0.03, 0.025), at, DMat3::IDENTITY);
    }

    /// Hand tools hung on a board or leant on it.
    fn tool(&mut self, at: DVec3, kind: u32) {
        let steel = coat(F::Polished, 0.55, 0.56, 0.57);
        let ash = coat(F::Wood, 0.52, 0.34, 0.16);
        match kind % 4 {
            0 => {
                self.put(130, || crate::works::pierced(&[p2(-0.05, 0.40), p2(-0.045, -0.10), p2(0.065, -0.10), p2(0.0, 0.42)], &[], -0.0008, 0.0008), steel, at, DMat3::IDENTITY);
                self.put(131, || crate::works::pierced(&crate::works::round_rect(p2(-0.055, -0.22), p2(0.075, -0.08), 0.035), &[crate::works::round_rect(p2(-0.022, -0.19), p2(0.045, -0.12), 0.025)], -0.011, 0.011), ash, at, DMat3::IDENTITY);
            }
            1 => {
                self.put(132, || turned(&[(0.0, -0.20), (0.015, -0.20), (0.017, -0.12), (0.011, 0.02), (0.012, 0.12), (0.0, 0.12)], 14), ash, at, DMat3::IDENTITY);
                self.put(133, || {
                    let mut m = moved(turned(&[(0.0, 0.0), (0.014, 0.0), (0.015, 0.02), (0.010, 0.03), (0.012, 0.08), (0.0, 0.082)], 18), DMat3::from_rotation_z(FRAC_PI_2), v(0.045, 0.115, 0.0));
                    join(&mut m, &sheet(8, 6, |u, t| { let a = u * TAU; v(0.045 - 0.12 * t - 0.06, 0.115 - 0.03 * t * t + 0.009 * (1.0 - 0.7 * t) * a.sin(), 0.011 * a.cos()) }));
                    m
                }, coat(F::CastIron, 0.09, 0.09, 0.095), at, DMat3::IDENTITY);
            }
            2 => {
                self.put(134, || crate::works::pierced(&[p2(-0.012, -0.10), p2(0.012, -0.10), p2(0.012, 0.08), p2(0.034, 0.11), p2(0.030, 0.155), p2(0.014, 0.125), p2(-0.014, 0.125), p2(-0.030, 0.155), p2(-0.034, 0.11), p2(-0.012, 0.08)], &[], -0.0035, 0.0035), steel, at, DMat3::IDENTITY);
            }
            _ => {
                let coil: Vec<DVec3> = (0..=150).map(|i| { let a = f64::from(i) / 30.0 * TAU; v(a.sin() * (0.10 + 0.004 * (a * 0.31).sin()), a.cos() * 0.13, 0.004 + 0.010 * f64::from(i) / 30.0) }).collect();
                self.put(135, || tube(&coil, 0.006, 8), coat(F::Cloth, 0.42, 0.32, 0.18), at, DMat3::IDENTITY);
            }
        }
    }

    fn oyster(&mut self, at: DVec3) {
        let (a, q) = (self.r() * TAU, 0.8 + 0.4 * self.r() as f32);
        let turn = yaw(a) * DMat3::from_rotation_x(0.25);
        let ring = |r: f64, a: f64| v(r * a.sin() * 0.036 * (1.0 + 0.08 * (a * 5.0).sin()), 0.0, r * a.cos() * 0.052 * (1.0 + 0.06 * (a * 7.0).cos()));
        self.put(140, || sheet(30, 8, |u, t| ring(t, u * TAU) + v(0.0, -0.016 * (1.0 - t * t), 0.0)), coat(F::Enamel, 0.62 * q, 0.60 * q, 0.55 * q), at + v(0.0, 0.018, 0.0), turn);
        self.put(141, || sheet(20, 6, |u, t| ring(t * 0.7, u * TAU) + v(0.0, -0.002 - 0.006 * t * t + 0.0015 * (u * 40.0).sin() * t, 0.0)), coat(F::Enamel, 0.42, 0.37, 0.29), at + v(0.0, 0.016, 0.0), turn);
    }

    fn sack(&mut self, at: DVec3, words: &str) {
        self.put(144, || sheet(36, 24, |u, t| {
            let (a, e) = (u * TAU, 4.0f64);
            let fat = (1.0 - (2.0 * t - 0.95).abs().powf(3.2)).max(0.0).powf(0.42) * (1.0 + 0.02 * (a * 6.0 + t * 9.0).sin());
            let k = (a.sin().abs().powf(e) + a.cos().abs().powf(e)).powf(-1.0 / e);
            v(0.10 * fat * k * a.sin(), 0.30 * t, 0.065 * fat * k * a.cos())
        }), coat(F::Cloth, 0.40, 0.29, 0.16), at, DMat3::IDENTITY);
        let tall = 0.13 / width(words, 1.0);
        self.w.add(moved(cut(words, tall.min(0.05), 0.0008), DMat3::IDENTITY, at + v(0.0, 0.13, 0.0665)), coat(F::Print, 0.05, 0.03, 0.02));
    }

    fn poster(&mut self, at: DVec3, words: &str, size: DVec2) {
        let (p, i) = one_of(&[([0.80, 0.76, 0.64], [0.58, 0.04, 0.03]), ([0.86, 0.60, 0.10], [0.03, 0.03, 0.03]), ([0.05, 0.16, 0.30], [0.88, 0.84, 0.72]), ([0.80, 0.78, 0.70], [0.03, 0.08, 0.20])], self.r());
        self.w.block_turned(at, size.extend(0.002), 0.0004, coat(F::Print, p[0], p[1], p[2]), DMat3::IDENTITY);
        let ink = coat(F::Print, i[0], i[1], i[2]);
        let rows: Vec<&str> = words.split(' ').collect();
        for (k, l) in rows.iter().enumerate() {
            let tall = (size.x * 0.84 / width(l, 1.0)).min(size.y * 0.72 / rows.len() as f64);
            let y = size.y * (0.36 - 0.80 * (k as f64 + 0.75) / rows.len() as f64);
            self.w.add(moved(cut(l, tall, 0.0006), DMat3::IDENTITY, at + v(0.0, y, 0.0012)), ink);
        }
        self.w.block_turned(at + v(0.0, size.y * 0.43, 0.0012), v(size.x * 0.86, 0.006, 0.0008), 0.0002, ink, DMat3::IDENTITY);
    }

    fn book(&mut self, at: DVec3, a: f64, thick: f64, tall: f64) {
        let c = one_of(&[[0.35, 0.08, 0.05], [0.05, 0.13, 0.22], [0.50, 0.38, 0.14], [0.55, 0.53, 0.46], [0.09, 0.18, 0.10], [0.20, 0.11, 0.07], [0.08, 0.08, 0.09]], self.r());
        self.block(at, v(thick, tall, tall * 0.70), coat(F::Print, c[0], c[1], c[2]), a);
    }
}

const HOUSE: [[f32; 3]; 6] = [[0.60, 0.07, 0.04], [0.75, 0.55, 0.10], [0.05, 0.20, 0.12], [0.06, 0.14, 0.34], [0.78, 0.74, 0.62], [0.12, 0.11, 0.11]];
fn wine(t: f64) -> Coat {
    let c = one_of(&[[0.030, 0.075, 0.025], [0.16, 0.055, 0.012], [0.30, 0.13, 0.03], [0.55, 0.60, 0.56]], t);
    coat(F::Enamel, c[0], c[1], c[2])
}

/// Goods on the floor of a shop window from `x0` to `x1`; the floor is at `y`, the glass at
/// z = -0.27 and the back of the window at z = -1.15.
pub fn window(w: &mut Works, trade: Trade, x0: f64, x1: f64, y: f64, seed: u32) {
    let mut s = Stock { w, kept: vec![], seed, n: 0 };
    let (long, mid) = (x1 - x0, (x0 + x1) * 0.5);
    let row = |pitch: f64, edge: f64| -> Vec<f64> {
        let n = (((long - 2.0 * edge) / pitch) as usize).max(1);
        let gap = (long - 2.0 * edge) / n as f64;
        (0..n).map(|i| x0 + edge + (i as f64 + 0.5) * gap).collect()
    };
    match trade {
        Trade::Lamps => {
            for (i, x) in row(0.36, 0.10).into_iter().enumerate() {
                if i % 3 == 2 { s.ship_lantern(v(x, y, -0.60)) } else { s.table_lamp(v(x, y, -0.62 - 0.12 * (i % 2) as f64), i % 2 == 0) }
            }
            for x in row(0.55, 0.2) {
                s.block(v(x, y, -0.98), v(0.40, 0.26, 0.24), coat(F::Wood, 0.30, 0.16, 0.07), 0.0);
                s.table_lamp(v(x, y + 0.26, -0.98), s.seed.is_multiple_of(2));
            }
        }
        Trade::Tools => {
            for (i, x) in row(0.19, 0.10).into_iter().enumerate() {
                let c = HOUSE[i % 6];
                s.tin(v(x, y, -0.56), true, c);
                if i % 2 == 0 { s.tin(v(x + 0.05, y + 0.19, -0.56), true, HOUSE[(i + 2) % 6]) }
            }
            let board = coat(F::Wood, 0.42, 0.29, 0.16);
            s.block(v(mid, y + 0.25, -1.08), v(long - 0.1, 1.15, 0.02), board, 0.0);
            for (i, x) in row(0.24, 0.12).into_iter().enumerate() {
                for l in 0..2 {
                    s.tool(v(x, y + 0.62 + 0.54 * f64::from(l), -1.055), i as u32 + l * 3);
                }
            }
        }
        Trade::Noodles => {
            for x in row(0.27, 0.10) { s.bowl(v(x, y, -0.55)); s.bowl(v(x + 0.01, y + 0.045, -0.55)); }
            for (i, x) in row(0.34, 0.15).into_iter().enumerate() {
                // bamboo steamers
                for l in 0..2 + i as u32 % 3 {
                    s.put(150, || turned(&[(0.0, 0.012), (0.132, 0.012), (0.132, 0.0), (0.140, 0.0), (0.140, 0.072), (0.132, 0.072), (0.132, 0.018), (0.0, 0.018)], 40), coat(F::Wood, 0.56, 0.40, 0.20), v(x, y + 0.074 * f64::from(l), -0.88), DMat3::IDENTITY);
                }
                s.put(151, || turned(&[(0.142, 0.0), (0.142, 0.02), (0.10, 0.036), (0.0, 0.046)], 40), coat(F::Wood, 0.60, 0.45, 0.24), v(x, y + 0.074 * (2 + i % 3) as f64, -0.88), DMat3::IDENTITY);
            }
        }
        Trade::Books => {
            for x in row(0.30, 0.10) {
                let (a, t) = ((s.r() - 0.5) * 0.3, 0.20 + 0.06 * s.r());
                let c = one_of(&HOUSE, s.r());
                let turn = yaw(a) * DMat3::from_rotation_x(-0.22);
                s.w.block_turned(v(x, y + t * 0.5, -0.56), v(t * 0.7, t, 0.028), 0.002, coat(F::Print, c[0], c[1], c[2]), turn);
                let q = one_of(&HOUSE, s.r());
                s.w.block_turned(v(x, y + t * 0.5, -0.56) + turn * v(0.0, t * 0.12, 0.0145), v(t * 0.46, t * 0.26, 0.001), 0.0002, coat(F::Print, q[0], q[1], q[2]), turn);
            }
            for x in row(0.42, 0.12) {
                for l in 0..4 + (s.r() * 5.0) as u32 {
                    let (c, a) = (one_of(&HOUSE, s.r()), (s.r() - 0.5) * 0.5);
                    s.block(v(x, y + 0.034 * f64::from(l), -0.90), v(0.24, 0.033, 0.17), coat(F::Print, c[0] * 0.7, c[1] * 0.7, c[2] * 0.7), a);
                }
            }
        }
        Trade::Tailor => {
            for (i, x) in row(0.80, 0.18).into_iter().enumerate() { let a = if i % 2 == 0 { 0.25 } else { -0.3 }; s.dress_form(v(x, y, -0.86), a) }
            for x in row(0.80, 0.55) { for k in 0..3 { s.cloth_roll(v(x + 0.14 * f64::from(k) - 0.14, y, -0.54), 0.5, yaw(FRAC_PI_2 * 0.92)); } s.cloth_roll(v(x, y + 0.105, -0.54), 0.5, yaw(FRAC_PI_2 * 0.92)); }
        }
        Trade::Flowers => {
            for x in row(0.34, 0.10) { s.flowers(v(x, y, -0.62)) }
            for x in row(0.36, 0.14) {
                s.block(v(x, y, -0.98), v(0.34, 0.30, 0.26), coat(F::Wood, 0.36, 0.24, 0.13), 0.0);
                s.flowers(v(x, y + 0.30, -0.98));
            }
        }
        Trade::Oysters => {
            s.block(v(mid, y, -0.78), v(long - 0.12, 0.10, 0.62), coat(F::Stainless, 0.60, 0.61, 0.61), 0.0);
            // crushed ice, heaped
            for _ in 0..(long * 150.0) as u32 {
                let (a, b, c) = (s.r(), s.r(), s.r());
                let q = 0.022 + 0.030 * s.r();
                s.w.block_turned(v(x0 + 0.12 + (long - 0.24) * a, y + 0.10 + 0.045 * (PI * b).sin() + 0.02 * c, -1.05 + 0.54 * b), DVec3::splat(q), 0.002, coat(F::Enamel, 0.72, 0.80, 0.84), DMat3::from_euler(bevy_math::EulerRot::XYZ, a * 9.0, b * 11.0, c * 13.0));
            }
            for x in row(0.105, 0.14) { for z in 0..4 { s.oyster(v(x + 0.05 * f64::from(z % 2), y + 0.155 + 0.02 * (f64::from(z) * 0.9).sin(), -0.60 - 0.13 * f64::from(z))) } }
            for x in row(0.50, 0.2) { s.put(142, || sheet(20, 16, |u, t| { let (a, b) = (u * TAU, t * PI); let r = 0.028 * b.sin(); v(r * a.cos(), 0.028 + r * a.sin(), 0.039 * b.cos() * (1.0 + 0.25 * b.cos().powi(8))) }), coat(F::Moulded, 0.86, 0.66, 0.06), v(x, y + 0.165, -0.53), yaw(x * 7.0)) }
        }
        Trade::Printer => {
            for (i, x) in row(0.50, 0.12).into_iter().enumerate() {
                let words = ["GRAND BALL", "FERRY TIMES", "WET PAINT", "BOXING TONIGHT", "FERNBANK ISLAND FAIR", "ROOMS TO LET"][(i + seed as usize) % 6];
                s.poster(v(x, y + 0.62, -0.95 - 0.08 * (i % 2) as f64), words, p2(0.42, 0.62));
            }
            // cases of type
            for x in row(0.62, 0.12) {
                s.block(v(x, y, -0.60), v(0.56, 0.035, 0.36), coat(F::Wood, 0.30, 0.16, 0.07), 0.0);
                for k in 0..70 {
                    let q = 0.010 + 0.012 * s.r();
                    s.block(v(x - 0.25 + 0.0555 * f64::from(k % 10), y + 0.03, -0.74 + 0.047 * f64::from(k / 10)), v(q, 0.022, q * 1.3), coat(F::CastIron, 0.20, 0.20, 0.21), 0.0);
                }
            }
        }
        Trade::Records => {
            for x in row(0.36, 0.08) { s.sleeve(v(x, y, -0.55), 0.20, 0.0) }
            for x in row(0.36, 0.08) { s.block(v(x, y, -0.95), v(0.34, 0.36, 0.20), coat(F::Wood, 0.34, 0.19, 0.08), 0.0); s.sleeve(v(x, y + 0.36, -0.93), 0.14, 0.0) }
        }
        Trade::Shoes => {
            for (i, x) in row(0.33, 0.10).into_iter().enumerate() {
                let a = (s.r() - 0.5) * 0.8;
                s.shoe(v(x, y, -0.58), a, i % 3 == 1);
                s.block(v(x, y, -0.96), v(0.31, 0.20, 0.32), coat(F::Wood, 0.38, 0.24, 0.12), 0.0);
                s.shoe(v(x, y + 0.20, -0.96), a * 0.5, i % 3 != 1);
            }
        }
        Trade::Cafe => {
            for (i, x) in row(0.38, 0.12).into_iter().enumerate() { if i % 2 == 0 { s.cake(v(x, y, -0.62)) } else { s.cup(v(x - 0.08, y, -0.56)); s.cup(v(x + 0.08, y, -0.62)) } }
            for x in row(0.26, 0.12) { s.sack(v(x, y, -0.98), "LUNA COFFEE") }
        }
        Trade::Pianos => {
            if long > 1.75 { s.piano(v(mid, y, -0.98), 0.0) } else { for x in row(0.3, 0.1) { s.book(v(x, y, -0.7), 0.3, 0.02, 0.30) } }
        }
        Trade::Bakery => {
            for (i, x) in row(0.52, 0.10).into_iter().enumerate() {
                s.basket(v(x, y, -0.60), 0.44);
                for k in 0..5 { let a = (s.r() - 0.5) * 0.5; s.loaf(v(x + 0.05 * f64::from(k) - 0.10, y + 0.03 + 0.045 * f64::from(k % 3), -0.66 + 0.055 * f64::from(k % 4)), 0.25, a) }
                if i % 2 == 0 { s.cake(v(x, y, -0.97)) } else { for k in 0..7 { s.loaf(v(x - 0.12 + 0.04 * f64::from(k), y + 0.30, -1.0), 0.62, FRAC_PI_2 * 0.96) } s.block(v(x, y, -0.98), v(0.34, 0.30, 0.22), coat(F::Wood, 0.40, 0.25, 0.12), 0.0) }
            }
        }
        Trade::Art => {
            for (i, x) in row(0.95, 0.10).into_iter().enumerate() { s.easel(v(x, y - 0.45, -0.88), if i % 2 == 0 { 0.2 } else { -0.2 }) }
            for (i, x) in row(0.22, 0.10).into_iter().enumerate() { if i % 2 == 0 { s.brush_jar(v(x, y, -0.54)) } else { s.tin(v(x, y, -0.54), false, HOUSE[i % 6]) } }
        }
        Trade::Bicycles => {
            let at = v(mid, y, -0.72);
            if long > 1.75 { bicycle(s.w, at, seed) }
        }
        Trade::Bar => {
            for x in row(0.105, 0.10) { let c = wine(s.r()); s.bottle(v(x, y, -0.55 - 0.05 * (x * 40.0).sin()), c) }
            for x in row(0.105, 0.10) { let c = wine(s.r()); s.block(v(x, y, -0.96), v(0.106, 0.16, 0.16), coat(F::Wood, 0.20, 0.09, 0.035), 0.0); s.bottle(v(x, y + 0.16, -0.96), c) }
        }
    }
}

/// One of the garage's bicycles, standing side on, its lowest point at `at`.
fn bicycle(w: &mut Works, at: DVec3, seed: u32) {
    let one = crate::parked::bicycle(seed);
    w.append(&one, at, 0.0);
}

/// Shelves on the back wall at z = `back`, from x = 0.5 to `wide` - 0.5, and what stands in the room.
pub fn room(w: &mut Works, trade: Trade, wide: f64, back: f64, y: f64, seed: u32) {
    let wood = coat(F::Wood, 0.24, 0.12, 0.055);
    let mut s = Stock { w, kept: vec![], seed: seed ^ 0x5a5a, n: 0 };
    let (gap, first) = match trade {
        Trade::Records | Trade::Books => (0.42, 0.35),
        Trade::Bar | Trade::Cafe | Trade::Oysters | Trade::Noodles => (0.40, 1.15),
        _ => (0.46, 0.35),
    };
    let shelves = if first > 1.0 { 4 } else { 6 };
    for l in 0..shelves {
        let h = y + first + f64::from(l) * gap;
        s.w.block(v(0.5, h, back), v(wide - 0.5, h + 0.03, back + 0.34), 0.003, wood);
        let (h, z) = (h + 0.03, back + 0.17);
        let mut x = 0.62;
        while x < wide - 0.72 {
            let q = s.r();
            x += match trade {
                Trade::Books => { let t = 0.022 + 0.035 * q; let tall = 0.20 + 0.10 * s.r(); if s.r() > 0.05 { s.book(v(x, h, z), 0.0, t, tall) } t + 0.002 }
                Trade::Records => { if l < 3 { for k in 0..18 { let c = one_of(&HOUSE, s.r()); s.block(v(x + 0.0052 * f64::from(k), h, z), v(0.0044, 0.314, 0.314), coat(F::Print, c[0], c[1], c[2]), 0.0) } 0.105 } else { s.sleeve(v(x + 0.10, h, z), 0.12, 0.0); 0.36 } }
                Trade::Lamps => { if q > 0.6 { s.ship_lantern(v(x, h, z)) } else { s.table_lamp(v(x + 0.05, h - 0.03, z + 0.03), q < 0.25) } 0.36 }
                Trade::Tools => { let c = one_of(&HOUSE, s.r()); if q > 0.5 { s.tin(v(x, h, z), true, c); s.tin(v(x, h + 0.19, z), true, c); 0.18 } else if q > 0.2 { for k in 0..3 { s.tin(v(x, h + 0.111 * f64::from(k), z), false, c) } 0.085 } else { s.block(v(x + 0.06, h, z), v(0.20, 0.16, 0.24), coat(F::Print, c[0] * 0.6, c[1] * 0.6, c[2] * 0.6), 0.0); 0.24 } }
                Trade::Noodles => { if q > 0.4 { for k in 0..5 { s.put(33, || turned(&[(0.0, 0.008), (0.035, 0.008), (0.036, 0.0), (0.042, 0.0), (0.044, 0.012), (0.085, 0.045), (0.100, 0.080), (0.098, 0.081), (0.080, 0.048), (0.0, 0.020)], 36), coat(F::Enamel, 0.74, 0.74, 0.70), v(x, h + 0.036 * f64::from(k), z), DMat3::IDENTITY) } 0.23 } else { let c = wine(s.r()); s.bottle(v(x, h, z), c); 0.10 } }
                Trade::Tailor => { for k in 0..3 { s.cloth_roll(v(x + if k == 2 { 0.07 } else { 0.14 * f64::from(k) }, h + if k == 2 { 0.11 } else { 0.0 }, z), 0.3, yaw(FRAC_PI_2)) } 0.33 }
                Trade::Flowers => { if l > 3 { s.put(152, || turned(&[(0.0, 0.0), (0.05, 0.0), (0.075, 0.09), (0.05, 0.20), (0.035, 0.24), (0.05, 0.27), (0.047, 0.27), (0.0, 0.05)], 28), coat(F::Enamel, 0.20 + 0.4 * q as f32, 0.38, 0.40), v(x, h, z), DMat3::IDENTITY); 0.24 } else { 0.24 } }
                Trade::Oysters => { if q > 0.55 { s.plate(v(x + 0.06, h, z), 12); 0.30 } else { let c = wine(s.r()); s.bottle(v(x, h, z), c); 0.11 } }
                Trade::Printer => { for k in 0..5 { let c = one_of(&[[0.80, 0.78, 0.70], [0.62, 0.52, 0.34], [0.30, 0.42, 0.46]], s.r()); s.block(v(x + 0.10, h + 0.052 * f64::from(k), z), v(0.30, 0.050, 0.24), coat(F::Print, c[0], c[1], c[2]), 0.0) } 0.36 }
                Trade::Shoes => { s.shoe(v(x + 0.05, h, z), 0.1 * (q - 0.5), l % 3 == 2); 0.27 }
                Trade::Cafe => { if q > 0.5 { s.sack(v(x + 0.05, h, z), "LUNA COFFEE"); 0.24 } else { s.cup(v(x, h, z)); s.cup(v(x, h + 0.065, z)); 0.17 } }
                Trade::Pianos => { let t = 0.006 + 0.012 * q; let c = one_of(&HOUSE, s.r()); s.block(v(x, h, z), v(t, 0.31, 0.23), coat(F::Print, c[0], c[1], c[2]), 0.0); t + 0.001 }
                Trade::Bakery => { if l % 2 == 0 { s.loaf(v(x + 0.06, h, z), 0.25, FRAC_PI_2 * 0.9); 0.15 } else { s.loaf(v(x + 0.24, h, z - 0.06 + 0.12 * q), 0.62, 0.05); 0.09 } }
                Trade::Art => { if q > 0.6 { s.brush_jar(v(x, h, z)); 0.13 } else if q > 0.2 { let c = one_of(&HOUSE, s.r()); s.tin(v(x, h, z), false, c); 0.085 } else { s.block(v(x + 0.10, h, z), v(0.28, 0.34, 0.03), coat(F::Cloth, 0.76, 0.74, 0.68), 0.0); 0.32 } }
                Trade::Bicycles => { if q > 0.5 { s.put(153, || { let ring: Vec<DVec3> = (0..=64).map(|i| { let a = f64::from(i) / 64.0 * TAU; v(a.sin() * 0.175, 0.19 + a.cos() * 0.175, 0.0) }).collect(); tube(&ring, 0.014, 12) }, coat(F::Rubber, 0.03, 0.03, 0.03), v(x + 0.12, h, z), yaw(0.9)); 0.20 } else { let c = one_of(&HOUSE, s.r()); s.tin(v(x, h, z), false, c); 0.10 } }
                Trade::Bar => { let c = wine(q); s.bottle(v(x, h, z), c); 0.10 }
            };
        }
    }
    // counter, table or work in the room
    let cx = wide * 0.36;
    let top = y + 0.96;
    let bar = matches!(trade, Trade::Bar | Trade::Cafe | Trade::Oysters | Trade::Noodles);
    let half = if bar { (wide * 0.5 - 1.0).min(2.6) } else { 1.1 };
    let cx = if bar { wide * 0.5 } else { cx };
    s.w.block(v(cx - half, y, back + 1.2), v(cx + half, y + 0.92, back + 1.75), 0.008, wood);
    s.w.block(v(cx - half - 0.06, y + 0.92, back + 1.14), v(cx + half + 0.06, top, back + 1.81), 0.006, coat(F::Wood, 0.42, 0.26, 0.13));
    let z = back + 1.45;
    match trade {
        Trade::Bar | Trade::Cafe | Trade::Oysters | Trade::Noodles => {
            let n = (half * 2.0 / 0.62) as u32;
            for i in 0..n {
                let x = cx - half + (f64::from(i) + 0.5) * half * 2.0 / f64::from(n);
                s.stool(v(x, y, back + 2.15));
                match trade {
                    Trade::Cafe => s.cup(v(x, top, z + 0.1)),
                    Trade::Noodles => s.bowl(v(x, top, z + 0.1)),
                    Trade::Oysters => { s.plate(v(x, top, z + 0.1), 1); for k in 0..6 { let a = f64::from(k) / 6.0 * TAU; s.oyster(v(x + 0.075 * a.sin(), top + 0.012, z + 0.1 + 0.075 * a.cos())) } }
                    _ => { let c = wine(s.r()); s.bottle(v(x, top, z), c) }
                }
            }
        }
        Trade::Flowers => for i in 0..((wide - 1.6) / 0.42) as u32 { s.flowers(v(0.9 + 0.42 * f64::from(i), y, back + 0.62)) },
        Trade::Pianos => { s.piano(v(wide * 0.72, y, back + 2.4), 0.5); s.piano(v(wide * 0.25, y, back + 3.2), -0.4) }
        Trade::Tailor => { s.dress_form(v(wide * 0.70, y, back + 1.7), 0.4); s.cloth_roll(v(cx, top, z), 0.9, DMat3::IDENTITY) }
        Trade::Art => { s.easel(v(wide * 0.70, y, back + 1.9), -0.3); s.easel(v(wide * 0.84, y, back + 1.4), 0.2) }
        Trade::Bicycles => { bicycle(s.w, v(wide * 0.68, y, back + 2.0), seed + 1); bicycle(s.w, v(wide * 0.64, y, back + 2.8), seed + 2) }
        Trade::Bakery => for k in 0..4 { s.cake(v(cx - 0.8 + 0.5 * f64::from(k), top, z)) },
        Trade::Records => for k in 0..3 { let x = wide * 0.62 + 0.42 * f64::from(k); s.w.block(v(x - 0.19, y, back + 1.5), v(x + 0.19, y + 0.72, back + 2.7), 0.006, wood); for q in 0..14 { s.sleeve(v(x, y + 0.60, back + 1.62 + 0.075 * f64::from(q)), 0.30, 0.0) } },
        Trade::Books => for k in 0..12 { let (a, t) = (s.r(), 0.20 + 0.05 * s.r()); s.book(v(cx - 0.9 + 0.045 * f64::from(k), top, z), 0.1 * a, 0.035, t) },
        Trade::Lamps => for k in 0..3 { s.table_lamp(v(cx - 0.7 + 0.7 * f64::from(k), top, z), true) },
        Trade::Shoes => for k in 0..3 { s.shoe(v(cx - 0.7 + 0.6 * f64::from(k), top, z), 0.6, k == 1) },
        Trade::Tools => for k in 0..5 { s.tin(v(cx - 0.8 + 0.24 * f64::from(k), top, z), true, HOUSE[k as usize]) },
        Trade::Printer => { s.poster(v(wide * 0.75, y + 1.7, back + 0.36), "TWELVE HOUR PROOFS", p2(0.6, 0.9)); s.block(v(cx, top, z), v(0.7, 0.10, 0.44), coat(F::CastIron, 0.05, 0.05, 0.055), 0.0) }
    }
}
