// SPDX-License-Identifier: MPL-2.0
//! Lantern Reach, an original playable port. Geometry is already in world
//! space when emitted. The collision plan lives in showcase::village.
use bevy_math::{Vec3, vec3};
use foreplay_player::showcase::{Game, terrain, village::*};
use std::f32::consts::{PI, TAU};

const X: Vec3 = Vec3::X;
const Y: Vec3 = Vec3::Y;
const Z: Vec3 = Vec3::Z;
const LIME: u32 = 0x18_f0dfba;
const IVORY: u32 = 0x07_ffe9ba;
const SHALE: u32 = 0x03_6c6862;
const STONE: u32 = 0x03_b29e80;
const BRICK: u32 = 0x19_c77c51;
const OAK: u32 = 0x02_98613b;
const PINE: u32 = 0x02_bb8754;
const DARK: u32 = 0x02_482f2b;
const GREEN: u32 = 0x05_34655c;
const PATINA: u32 = 0x05_488d7c;
const IRON: u32 = 0x05_2e4448;
const GOLD: u32 = 0x05_e7ac51;
const GLOW: u32 = 0x06_ffad4e;
const PANE: u32 = 0x09_386376;
const RED: u32 = 0x0a_c6492c;
const NAVY: u32 = 0x0a_23475b;
const CLOTH: u32 = 0x0a_ffe2a1;

fn ground(p: Vec3) -> Vec3 {
    vec3(p.x, terrain::offset(Game::Hyper, p.x, p.z), p.z)
}
fn circle(t: f32) -> Vec3 {
    X * t.cos() - Z * t.sin()
}

struct Mesh<'a>(&'a mut dyn FnMut([Vec3; 3], u32));
impl Mesh<'_> {
    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: u32) {
        (self.0)([a, b, c], col);
        (self.0)([a, c, d], col);
    }
    fn local(&mut self, base: Vec3, z: Vec3, draw: impl FnOnce(&mut Mesh<'_>)) {
        let x = Y.cross(z);
        let mut emit = |points: [Vec3; 3], color| {
            (self.0)(points.map(|p| base + x * p.x + Y * p.y + z * p.z), color)
        };
        draw(&mut Mesh(&mut emit));
    }
    fn panel(&mut self, p: Vec3, u: Vec3, v: Vec3, col: u32) {
        self.quad(p - u - v, p + u - v, p + u + v, p - u + v, col);
    }
    fn solid(&mut self, p: Vec3, u: Vec3, v: Vec3, w: Vec3, col: u32) {
        for (a, b, c) in [(u, v, w), (v, w, u), (w, u, v)] {
            self.panel(p + c, a, b, col);
            self.panel(p - c, -a, b, col);
        }
    }
    fn block(&mut self, p: Vec3, size: Vec3, col: u32) {
        self.solid(
            p,
            X * (size.x * 0.5),
            Y * (size.y * 0.5),
            Z * (size.z * 0.5),
            col,
        );
    }
    fn rod(&mut self, a: Vec3, b: Vec3, width: f32, col: u32) {
        let axis = (b - a).normalize();
        let side = axis.any_orthonormal_vector() * (width * 0.5);
        self.solid((a + b) * 0.5, side, axis.cross(side), (b - a) * 0.5, col);
    }
    fn drum(&mut self, p: Vec3, r: f32, top: f32, height: f32, n: usize, col: u32) {
        let q = p + Y * height;
        for i in 0..n {
            let a = circle(TAU * i as f32 / n as f32);
            let b = circle(TAU * (i + 1) as f32 / n as f32);
            self.quad(p + r * a, p + r * b, q + top * b, q + top * a, col);
            (self.0)([p, p + r * b, p + r * a], col);
            (self.0)([q, q + top * a, q + top * b], col);
        }
    }

    fn casement(&mut self, p: Vec3, w: f32, h: f32, lit: bool, shutters: Option<u32>) {
        self.block(p, vec3(w + 0.15, h + 0.15, 0.14), DARK);
        self.panel(
            p + Z * 0.073,
            X * (w * 0.5),
            Y * (h * 0.5),
            if lit { 0x1b_e1894b } else { PANE },
        );
        for sign in [-1., 1.] {
            self.block(
                p + Y * (sign * (h * 0.5 + 0.075)),
                vec3(w + 0.34, 0.105, 0.25),
                IVORY,
            );
            if let Some(ink) = shutters {
                let q = p + X * (sign * (w * 0.5 + 0.23)) + Z * 0.06;
                self.block(q, vec3(0.28, h, 0.09), ink);
                for y in [-0.36, 0.36] {
                    self.block(q + Y * (h * y) + Z * 0.056, vec3(0.29, 0.045, 0.023), IRON);
                }
            }
        }
        self.block(p + Z * 0.09, vec3(0.049, h, 0.052), IVORY);
        self.block(p + Z * 0.091 + Y * (h * 0.16), vec3(w, 0.046, 0.05), IVORY);
    }

    fn entry(&mut self, p: Vec3, trim: u32) {
        self.block(p + vec3(0., 0.09, 0.31), vec3(2., 0.18, 0.66), STONE);
        self.block(p + vec3(0., 0.2, 0.18), vec3(1.78, 0.12, 0.38), IVORY);
        self.block(p + Y * 1.32, vec3(1.64, 2.34, 0.19), DARK);
        self.block(p + Y * 1.3 + Z * 0.09, vec3(1.28, 2.15, 0.11), trim);
        for s in [-1., 1.] {
            let q = p + vec3(s * 0.31, 1.01, 0.15);
            self.block(q, vec3(0.515, 1.22, 0.055), OAK);
            self.block(q + Y * 0.94, vec3(0.5, 0.49, 0.057), PANE);
            self.block(
                q + X * (s * 0.435) + Y * 0.38,
                vec3(0.15, 2.21, 0.16),
                IVORY,
            );
        }
        self.block(p + vec3(0.12, 1.2, 0.22), vec3(0.105, 0.1, 0.12), GOLD);
        for i in 0..9 {
            let arch = |n: usize| {
                let a = PI * n as f32 / 9.;
                vec3(0.755 * a.cos(), 2.35 + 0.36 * a.sin(), 0.159)
            };
            let (a, b) = (arch(i), arch(i + 1));
            (self.0)([p + vec3(0., 2.35, 0.156), p + a, p + b], PANE);
            self.rod(p + a, p + b, 0.155, if i == 4 { GOLD } else { IVORY });
        }
    }

    fn lantern(&mut self, p: Vec3) {
        self.rod(p - Z * 0.36, p, 0.065, IRON);
        self.drum(p - Y * 0.16, 0.19, 0.053, 0.16, 6, GREEN);
        self.drum(p - Y * 0.47, 0.115, 0.152, 0.31, 6, GLOW);
        self.drum(p - Y * 0.54, 0.075, 0.159, 0.07, 6, IRON);
    }

    fn pennant(&mut self, p: Vec3, trade: Trade, accent: u32) {
        self.rod(p, p + Z * 1.4, 0.087, IRON);
        self.rod(p - Y * 0.5, p + Z * 0.59, 0.06, GOLD);
        for side in [-1., 1.] {
            let q = p + Z * (0.9 + side * 0.32);
            self.rod(q, q - Y * 0.31, 0.026, IRON);
        }
        self.local(p + Z * 0.9 - Y * 0.66, X, |m| {
            m.block(Vec3::ZERO, vec3(0.99, 0.81, 0.11), GOLD);
            m.block(Vec3::ZERO, vec3(0.9, 0.72, 0.13), accent);
            for s in [-1., 1.] {
                let p = Z * 0.087 * s;
                match trade {
                    Trade::Inn => {
                        m.block(p, vec3(0.34, 0.42, 0.045), CLOTH);
                        m.block(p + Y * 0.18, vec3(0.42, 0.095, 0.07), GOLD);
                        let q = p + X * 0.28;
                        m.block(q, vec3(0.047, 0.24, 0.043), CLOTH);
                        for sign in [-1., 1.] {
                            m.block(
                                p + X * 0.21 + Y * (0.112 * sign),
                                vec3(0.16, 0.041, 0.043),
                                CLOTH,
                            );
                        }
                    }
                    Trade::Exchange => {
                        for i in 0..4 {
                            let at = |j| {
                                let t = j as f32 * PI * 0.5;
                                p + X * t.cos() * 0.3 + Y * t.sin() * 0.24
                            };
                            m.rod(at(i), at(i + 1), 0.047, CLOTH);
                        }
                        m.block(p, Vec3::splat(0.14), GOLD);
                    }
                    _ => {
                        m.rod(p - X * 0.22, p + X * 0.16, 0.21, CLOTH);
                        m.rod(p + X * 0.15, p + X * 0.32 + Y * 0.14, 0.088, GOLD);
                        m.rod(p + X * 0.15, p + X * 0.32 - Y * 0.14, 0.088, GOLD);
                    }
                }
            }
        });
    }

    fn canopy(&mut self, p: Vec3, w: f32, ink: u32) {
        let step = w / 9.;
        for i in 0..9 {
            let color = if i % 2 == 0 { ink } else { CLOTH };
            let q = p + X * ((i as f32 - 4.) * step);
            let v = Y * 0.21 - Z * 0.55;
            self.solid(
                q - v,
                X * (step * 0.5),
                v,
                v.normalize().cross(-X) * 0.022,
                color,
            );
            let end = q - v * 2.;
            self.block(end - Y * 0.075, vec3(step, 0.16, 0.043), color);
            (self.0)(
                [
                    end - X * (step * 0.5) - Y * 0.14,
                    end - Y * 0.25,
                    end + X * (step * 0.5) - Y * 0.14,
                ],
                color,
            );
        }
        for s in [-1., 1.] {
            let q = p + X * ((w * 0.5 - 0.06) * s);
            self.rod(q - Y * 0.85, q + Z * 1.05 - Y * 0.42, 0.056, DARK);
        }
    }

    fn shop(&mut self, s: Shop, i: usize) {
        let w = s.width;
        let d = s.depth;
        let center = -Z * (d * 0.5);
        let h = 3.33 + (s.floors - 1) as f32 * 2.73;
        let gable = 1.15 + w * 0.127;
        let wall = [
            LIME,
            0x18_f6d2a7,
            0x18_eddcae,
            0x18_f7e7d1,
            0x18_efe3c0,
            BRICK,
        ][i % 6];
        let accent = [RED, GREEN, NAVY, 0x0a_c58c2f][i % 4];
        let roof = [GREEN, 0x05_30595c, 0x05_88553d, PATINA][i % 4];
        self.block(center - Y * 0.59, vec3(w + 0.25, 1.73, d + 0.25), STONE);
        self.block(center + Y * (h * 0.5), vec3(w, h, d), wall);
        for level in 0..s.floors {
            let y = if level == 0 {
                1.56
            } else {
                1.92 + 2.73 * level as f32
            };
            self.block(
                center + Y * (y - 1.31),
                vec3(w + 0.19, 0.13, d + 0.18),
                if level == 0 { IVORY } else { DARK },
            );
            for face in [Z, X, -X, -Z] {
                let front = face == Z;
                let across = if face.z != 0. { w } else { d };
                let depth = if face.z != 0. { d } else { w };
                self.local(center + face * (depth * 0.5), face, |m| {
                    let bays = if across >= 6.1 { 3 } else { 2 };
                    if front && level == 0 {
                        m.entry(Vec3::ZERO, accent);
                        for sign in [-1., 1.] {
                            let width = (across * 0.5 - 1.69).clamp(0.54, 1.95);
                            let x = sign * (across * 0.245 + 0.37);
                            m.casement(vec3(x, y, 0.028), width, 1.47, true, None);
                            if across >= 5.5 {
                                m.canopy(vec3(x, 2.88, 0.), width + 0.65, accent);
                            }
                            m.lantern(vec3(sign * 1.02, 2.53, 0.34));
                        }
                        if matches!(s.trade, Trade::Exchange | Trade::Inn | Trade::Fish) {
                            m.pennant(vec3(w * 0.5 - 0.48, 3.69, 0.), s.trade, accent);
                        }
                    } else {
                        for slot in 0..bays {
                            let x = across * ((slot as f32 + 0.5) / bays as f32 - 0.5);
                            m.casement(
                                vec3(x, y, 0.021),
                                if s.trade == Trade::Conservatory {
                                    1.93
                                } else {
                                    1.04
                                },
                                if s.trade == Trade::Conservatory {
                                    2.22
                                } else {
                                    1.39
                                },
                                (slot + i + level as usize) % 5 == 0,
                                front.then_some(accent),
                            );
                        }
                    }
                });
            }
        }
        for side in [-1., 1.] {
            for front in [-1., 1.] {
                self.block(
                    center + vec3(side * w * 0.5, h * 0.5, front * d * 0.5),
                    vec3(0.175, h, 0.175),
                    IVORY,
                );
            }
            let p = center + Y * h + Z * (side * d * 0.5);
            (self.0)(
                [
                    p - X * (side * w * 0.5),
                    p + X * (side * w * 0.5),
                    p + Y * gable,
                ],
                wall,
            );
            let a = center + Y * (h + gable);
            let b = center + Y * (h - 0.21) + X * side * (w * 0.5 + 0.43);
            let across = (b - a) * 0.5;
            let slope = Z * side * (d * 0.5 + 0.49);
            let normal = slope.cross(across).normalize();
            self.solid(
                (a + b) * 0.5,
                slope,
                across,
                normal * 0.087,
                if s.trade == Trade::Conservatory {
                    0x09_64a7a4
                } else {
                    roof
                },
            );
            for rib in 0..=10 {
                let z = slope * (rib as f32 / 5. - 1.) + normal * 0.095;
                self.rod(
                    a + z,
                    b + z,
                    0.059,
                    if rib == 0 || rib == 10 { GOLD } else { roof },
                );
            }
            self.rod(b - slope, b + slope, 0.19, DARK);
            self.rod(a + slope, b + slope, 0.205, IVORY);
            self.rod(
                p + Z * 0.07 * side,
                p + Z * 0.07 * side + Y * gable,
                0.14,
                DARK,
            );
        }
        self.block(center + Y * (h + gable), vec3(0.23, 0.21, d + 1.29), GOLD);
        if s.trade != Trade::Conservatory {
            let vent = center + vec3(-w * 0.24, h + gable - 0.22, -d * 0.22);
            self.block(vent, vec3(0.62, 2.09, 0.68), BRICK);
            self.block(vent + Y * 1.05, vec3(0.78, 0.18, 0.83), SHALE);
            for side in [-1., 1.] {
                self.drum(
                    vent + Y * 1.14 + Z * (side * 0.17),
                    0.15,
                    0.13,
                    0.33,
                    8,
                    RED,
                );
            }
        }
        if s.trade == Trade::Crier {
            let board = vec3(2.1, 1.59, 0.17);
            self.block(board, vec3(2.01, 1.68, 0.16), OAK);
            for j in 0..5 {
                let q = board
                    + vec3(
                        ((j % 3) as f32 - 1.) * 0.56,
                        0.32 - (j / 3) as f32 * 0.64,
                        0.09,
                    );
                self.block(
                    q,
                    vec3(0.46, 0.56, 0.022),
                    if j == 1 { 0x0a_eec979 } else { CLOTH },
                );
                self.block(q + vec3(0., 0.21, 0.025), Vec3::splat(0.07), RED);
                for row in 0..3 {
                    self.block(
                        q + vec3(0., 0.068 - row as f32 * 0.10, 0.019),
                        vec3(0.28, 0.023, 0.01),
                        DARK,
                    );
                }
            }
        }
    }

    fn lighthouse(&mut self) {
        // Stepped masonry and paired patinated galleries. The broad white
        // silhouette remains legible when viewed from the south promenade.
        for (bottom, h, r, t, c) in [
            (-2.0, 2.45, LIGHTHOUSE_RADIUS, LIGHTHOUSE_RADIUS, SHALE),
            (0.45, 0.23, 3.43, 3.16, IVORY),
            (0.68, 0.49, 3.13, 2.81, BRICK),
            (1.17, 3.95, 2.8, 2.48, LIME),
            (5.12, 1.27, 2.48, 2.38, RED),
            (6.39, 3.93, 2.38, 2.06, IVORY),
            (10.32, 1.27, 2.06, 1.95, RED),
            (11.59, 3.25, 1.95, 1.71, LIME),
            (14.84, 0.64, 1.71, 2.43, STONE),
            (15.48, 0.18, 2.49, 2.49, GREEN),
            (15.66, 0.15, 2.55, 2.55, GOLD),
            (15.81, 0.67, 1.59, 1.53, IRON),
            (16.48, 0.18, 1.69, 1.69, GOLD),
            (16.66, 2.09, 1.42, 1.42, GLOW),
            (18.75, 0.22, 1.76, 1.89, IRON),
            (18.97, 0.12, 2.03, 2.03, GOLD),
            (19.09, 1.08, 2.01, 0.72, PATINA),
            (20.17, 0.69, 0.72, 0.29, GREEN),
            (20.86, 0.32, 0.36, 0.28, GOLD),
            (21.18, 1.94, 0.066, 0.043, IRON),
        ] {
            self.drum(Y * bottom, r, t, h, 24, c);
        }
        for i in 0..24 {
            let spoke = |j| circle(TAU * j as f32 / 24.);
            let (a, b) = (spoke(i), spoke(i + 1));
            let foot = a * 2.39 + Y * 15.8;
            self.rod(foot, foot + Y * 0.91, 0.062, IRON);
            for h in [16.19, 16.68] {
                self.rod(a * 2.39 + Y * h, b * 2.39 + Y * h, 0.066, GREEN);
            }
            if i % 2 == 0 {
                self.rod(a * 1.45 + Y * 16.58, a * 1.45 + Y * 18.8, 0.11, IRON);
                self.rod(a * 1.99 + Y * 19.13, a * 0.31 + Y * 20.89, 0.066, GOLD);
                self.rod(a * 1.72 + Y * 14.51, a * 2.33 + Y * 15.53, 0.185, STONE);
            }
            self.rod(a * 1.47 + Y * 17.68, b * 1.47 + Y * 17.68, 0.06, GREEN);
        }
        for (i, h) in [2.78, 4.25, 7.71, 9.28, 12.7, 14.03]
            .into_iter()
            .enumerate()
        {
            let z = circle(PI * (i as f32 / 3. - 0.83));
            self.local(z * (2.89 - h * 0.081) + Y * h, z, |m| {
                m.casement(Vec3::ZERO, 0.52, 0.9, i % 2 == 0, None)
            });
        }
        self.entry(Z * 2.74 + Y * 0.42, GREEN);
        for s in [-1., 1.] {
            self.lantern(vec3(s * 1.13, 2.91, 2.91));
        }
        for (a, b) in [(0., 1.25), (1.25, 2.71)] {
            let p = vec3(a, 23. - 0.17 * a, 0.14 * (3. * a).sin());
            let q = vec3(b, 23. - 0.17 * b, 0.14 * (3. * b).sin());
            self.quad(
                p,
                q,
                q - Y * (1. - 0.23 * b),
                p - Y * (1. - 0.23 * a),
                if a == 0. { RED } else { GOLD },
            );
        }
    }

    fn plot(&mut self, index: usize, depth: f32) {
        let b = BED_HALF;
        self.block(-Y * (depth * 0.5), vec3(b.x * 2., depth, b.z * 2.), BRICK);
        self.block(Vec3::ZERO, vec3(b.x * 2., 0.13, b.z * 2.), 0x03_624334);
        for s in [-1., 1.] {
            self.block(X * s * (b.x - 0.08), vec3(0.16, 0.35, b.z * 2.), PINE);
            self.block(
                Z * s * (b.z - 0.08),
                vec3(b.x * 2. - 0.32, 0.35, 0.16),
                PINE,
            );
        }
        for i in 0..4 {
            for j in 0..5 {
                let angle = 0.319 + (i * 7 + j * 11 + index * 41) as f32 * 1.83;
                let p = vec3(
                    -0.91 + i as f32 * 0.61 + angle.sin() * 0.052,
                    0.06,
                    -1.0 + j as f32 * 0.5 + angle.cos() * 0.042,
                );
                for k in 0..6 {
                    let d = circle(angle + k as f32 * TAU / 6.);
                    let t = Y.cross(d) * 0.103;
                    let m = p + Y * (0.137 + 0.074 * d.x) + d * 0.145;
                    let tip = m + d * 0.139 - Y * 0.047;
                    self.quad(
                        p,
                        m - t,
                        tip,
                        m + t,
                        [0x01_5e9038, 0x01_8ca43e, 0x01_417d40][k % 3],
                    );
                }
                if index % 2 == 0 {
                    let h = 0.16 + angle.cos() * 0.023;
                    self.drum(p + Y * 0.064, 0.101, h, 0.131, 7, 0x0a_de6325);
                    self.drum(p + Y * 0.195, h, 0.066, 0.102, 7, 0x0a_f58d22);
                    self.drum(p + Y * 0.297, 0.029, 0.022, 0.067, 5, 0x02_537145);
                } else {
                    for k in 0..3 {
                        let q = p
                            + Y * (0.33 + 0.14 * (angle + 2. * k as f32).sin())
                            + circle(angle + k as f32 * 2.15) * 0.129;
                        self.rod(p, q, 0.013, 0x01_60934a);
                        self.drum(
                            q,
                            0.054,
                            0.024,
                            0.16,
                            5,
                            [0x0a_c7a1ff, 0x0a_8960bf, 0x0a_b583dc][k],
                        );
                    }
                }
            }
        }
    }

    fn cargo(&mut self) {
        for p in [
            vec3(-0.66, 0.48, 0.23),
            vec3(0.41, 0.48, 0.17),
            vec3(-0.46, 1.45, 0.12),
        ] {
            self.block(p, Vec3::splat(0.94), PINE);
            for s in [-1., 1.] {
                let q = p + Z * s * 0.476;
                self.rod(
                    q + vec3(-0.45, -0.45, 0.),
                    q + vec3(0.45, 0.45, 0.),
                    0.083,
                    OAK,
                );
                self.block(p + Y * s * 0.4, vec3(1., 0.109, 1.), OAK);
                self.block(p + X * s * 0.39, vec3(0.09, 0.95, 1.), DARK);
            }
        }
    }

    fn wharf(&mut self) {
        // Piles and mooring rails sit outside the walkable fishing station.
        let start = ground(vec3(30.3, 0., 4.)) + Y * 0.18;
        for sign in [-1., 1.] {
            self.block(
                start + vec3(4.35, -0.18, 1.17 * sign),
                vec3(8.86, 0.26, 0.25),
                DARK,
            );
            for i in 0..5 {
                let p = start + vec3(i as f32 * 2.16, 0., 1.6 * sign);
                self.drum(p - Y * 3.25, 0.156, 0.124, 4.02, 8, OAK);
                self.drum(p + Y * 0.55, 0.145, 0.145, 0.12, 8, IRON);
                self.drum(p + Y * 0.77, 0.148, 0.114, 0.078, 8, IVORY);
            }
        }
        for i in 0..30 {
            let p = start + X * (0.292 * i as f32);
            self.block(p, vec3(0.281, 0.128, 3.51), [PINE, OAK, 0x02_b37843][i % 3]);
        }
        self.local(ground(CRANE), Z, |m| {
            m.block(-Y * 0.61, vec3(1.5, 2.04, 1.5), STONE);
            m.drum(Y * 0.41, 0.54, 0.32, 0.59, 10, IRON);
            m.block(Y * 2.86, vec3(0.43, 3.8, 0.43), DARK);
            let hook = vec3(4.79, 5.13, 0.);
            m.rod(vec3(-1.12, 4.06, 0.), hook, 0.32, PINE);
            m.rod(Y * 2.13, vec3(3.49, 4.84, 0.), 0.208, OAK);
            m.rod(hook, hook - Y * 3.19, 0.045, DARK);
            m.block(hook - Y * 3.46, vec3(0.77, 0.61, 0.77), OAK);
            m.block(hook - Y * 3.46, vec3(0.235, 0.646, 0.82), IRON);
            for i in 0..4 {
                m.drum(Y * (1.53 + i as f32 * 0.12), 0.33, 0.33, 0.098, 10, PINE);
            }
        });
        let freight = ground(FREIGHT);
        self.block(freight - Y * 0.54, vec3(2.76, 1.26, 1.68), SHALE);
        self.local(freight + Y * 0.09, -Z, |m| m.cargo());
        // An asymmetric lateen sail and clinker planking break the horizon.
        self.local(vec3(36., -1.81, 8.36), Z, |m| {
            for (y, h, a, b, color) in [
                (0., 0.76, 0.48, 0.93, DARK),
                (0.76, 0.22, 0.93, 1., NAVY),
                (0.98, 0.116, 1., 1.04, IVORY),
            ] {
                let edge = |i: usize| {
                    let q = circle(TAU * i as f32 / 14.);
                    vec3(q.x * 3.68, 0., q.z * (1.21 - 0.48 * q.x))
                };
                for i in 0..14 {
                    let (u, v) = (edge(i), edge(i + 1));
                    m.quad(
                        Y * y + u * a,
                        Y * y + v * a,
                        Y * (y + h) + v * b,
                        Y * (y + h) + u * b,
                        color,
                    );
                    if y > 0.9 {
                        (m.0)([Y * (y + h), Y * (y + h) + u * b, Y * (y + h) + v * b], OAK);
                    }
                }
            }
            m.drum(Y, 0.1, 0.059, 6.13, 9, PINE);
            m.rod(vec3(-2.85, 2.5, 0.), vec3(1.65, 7.34, 0.), 0.107, OAK);
            for i in 0..8 {
                let at = |j: usize| {
                    let t = j as f32 / 8.;
                    vec3(-2.79 + t * 4.4, 2.44 + t * 4.75, 0.17 * (t * PI).sin())
                };
                (m.0)(
                    [at(i), vec3(2.3, 1.25, 0.2), at(i + 1)],
                    if i == 6 { RED } else { CLOTH },
                );
            }
        });
    }
}

pub(crate) fn emit(mut push: impl FnMut([Vec3; 3], u32)) {
    let mut m = Mesh(&mut push);
    for (i, s) in SHOPS.into_iter().enumerate() {
        m.local(ground(s.front), s.facing, |m| m.shop(s, i));
    }
    m.local(ground(LIGHTHOUSE), Z, |m| m.lighthouse());
    m.wharf();
    for (i, bed) in BEDS.into_iter().enumerate() {
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for x in [-1., 0., 1.] {
            for z in [-1., 0., 1.] {
                let h = ground(bed + vec3(x * BED_HALF.x, 0., z * BED_HALF.z)).y;
                low = low.min(h);
                high = high.max(h);
            }
        }
        m.local(bed + Y * (high + 0.23), Z, |m| m.plot(i, high - low + 0.49));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waterfront_has_clear_centerline_and_grounded_structures() {
        let mut count = 0;
        let mut reached = [false; 10];
        let mut height = f32::NEG_INFINITY;
        emit(|tri, ink| {
            count += 1;
            assert!(matches!(ink >> 24,1..=10|24..=31));
            let [a, b, c] = tri;
            assert!((b - a).cross(c - a).length_squared() > 1e-14, "{tri:?}");
            for p in tri {
                assert!(p.is_finite());
                if (-36.0..=17.).contains(&p.z) {
                    assert!(p.x.abs() >= 3., "{p:?}");
                }
                for (i, shop) in SHOPS.iter().enumerate() {
                    if (p - ground(shop.front)).length() < 1.1 {
                        reached[i] = true;
                    }
                }
                height = height.max(p.y);
            }
        });
        assert!(reached.into_iter().all(|x| x));
        assert!(height > 25.);
        assert!((10000..50000).contains(&count), "{count} triangles");
        println!("Lantern Reach: {count} triangles, highest point {height:.2} m");
    }
}
