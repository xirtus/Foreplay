// SPDX-License-Identifier: MPL-2.0
//! One static triangle stream per showcase. All dimensions in metres.
//! The course snapshots supply the road, pier, paths and runway placements.
use bevy_math::{Vec3, vec3};
use foreplay_player::showcase::{
    Game,
    api::{LabView, Shape},
};
use std::f32::consts::{PI, TAU};

const X: Vec3 = Vec3::X;
const Y: Vec3 = Vec3::Y;
const Z: Vec3 = Vec3::Z;
const STEEL: u32 = 0x05_465665;
const ZINC: u32 = 0x05_96a7ac;
const BRASS: u32 = 0x05_d39a48;
const AMBER: u32 = 0x06_ffcb69;
const GLASS: u32 = 0x09_367082;
const WHITE: u32 = 0x07_e7debe;
const CORAL: u32 = 0x0a_cc4834;
const STONE: u32 = 0x03_b6aa89;
const TIMBER: u32 = 0x02_754833;

fn radial(angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    X * c - Z * s
}
fn arc(angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    X * c + Y * s
}

struct Mesh<'a>(&'a mut dyn FnMut([Vec3; 3], u32));
impl Mesh<'_> {
    fn quad(&mut self, [a, b, c, d]: [Vec3; 4], color: u32) {
        (self.0)([a, b, c], color);
        (self.0)([a, c, d], color);
    }
    fn span(&mut self, front: [Vec3; 4], offset: Vec3, color: u32) {
        let back = front.map(|p| p + offset);
        self.quad(front, color);
        self.quad([back[3], back[2], back[1], back[0]], color);
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.quad([front[j], front[i], back[i], back[j]], color);
        }
    }
    fn block(&mut self, center: Vec3, size: Vec3, color: u32) {
        let h = size * 0.5;
        let p = center + Z * h.z;
        let (u, v) = (X * h.x, Y * h.y);
        self.span(
            [p - u - v, p + u - v, p + u + v, p - u + v],
            -Z * size.z,
            color,
        );
    }
    fn bar(&mut self, a: Vec3, b: Vec3, width: f32, color: u32) {
        let dir = (b - a).normalize();
        let u = dir.any_orthonormal_vector() * (width * 0.5);
        let v = u.cross(dir);
        self.span([a - u - v, a + u - v, a + u + v, a - u + v], b - a, color);
    }
    // Low polygon turned stone, drum, column and lantern sections.
    fn drum(&mut self, base: Vec3, height: f32, r: f32, top: f32, sides: usize, color: u32) {
        let end = base + Y * height;
        for i in 0..sides {
            let a = radial(TAU * i as f32 / sides as f32);
            let b = radial(TAU * (i + 1) as f32 / sides as f32);
            self.quad(
                [base + r * a, base + r * b, end + top * b, end + top * a],
                color,
            );
            (self.0)([base, base + r * b, base + r * a], color);
            (self.0)([end, end + top * a, end + top * b], color);
        }
    }
    fn balcony(&mut self, p: Vec3, r: f32, h: f32, n: usize) {
        for i in 0..n {
            let a = p + radial(TAU * i as f32 / n as f32) * r;
            let b = p + radial(TAU * (i + 1) as f32 / n as f32) * r;
            self.bar(a, a + Y * h, 0.053, STEEL);
            for level in [0.47, 1.] {
                self.bar(a + Y * (h * level), b + Y * (h * level), 0.044, STEEL);
            }
        }
    }

    fn votive(&mut self, p: Vec3) {
        for (y, h, r, t, c) in [
            (0., 0.18, 0.46, 0.39, STONE),
            (0.18, 0.10, 0.38, 0.29, BRASS),
            (0.28, 0.79, 0.26, 0.18, 0x03_607371),
            (1.07, 0.09, 0.21, 0.28, BRASS),
            (1.16, 0.35, 0.21, 0.52, 0x05_854631),
            (1.51, 0.07, 0.54, 0.54, BRASS),
            (1.58, 0.12, 0.47, 0.35, 0x06_ff7d31),
        ] {
            self.drum(p + Y * y, h, r, t, 12, c);
        }
        for i in 0..9 {
            let angle = i as f32 * 2.4;
            let q = p + Y * 1.65 + radial(angle) * 0.24;
            let tip = q + Y * (0.46 + angle.sin() * 0.16) + X * 0.13;
            for j in 0..5 {
                let dir = |k: i32| radial(k as f32 * TAU / 5.) * 0.128;
                (self.0)(
                    [q + dir(j), q + dir(j + 1), tip],
                    if i % 3 == 0 { 0x06_ff982e } else { AMBER },
                );
            }
        }
    }
    fn garden(&mut self, view: &LabView, end: Vec3) {
        // A pair of tessellated borders on each authored paving slab.
        for (index, slab) in view
            .items
            .iter()
            .filter(|i| i.shape == Shape::Box && i.size.y == 0.04)
            .enumerate()
        {
            for side in [-1., 1.] {
                // Paired compass rosettes inset in alternating verge stones.
                let tile = slab.position + X * side * (slab.size.x * 0.5 + 0.62);
                if index % 2 == 0 {
                    self.drum(tile - Y * 0.025, 0.038, 0.59, 0.578, 16, 0x03_978c74);
                    self.drum(tile + Y * 0.013, 0.004, 0.523, 0.523, 16, BRASS);
                    self.drum(tile + Y * 0.017, 0.003, 0.464, 0.464, 16, 0x03_2f5658);
                    for j in 0..8 {
                        let q = tile + Y * 0.024;
                        let dir = radial(TAU * j as f32 / 8.);
                        let tangent = dir.cross(Y) * 0.073;
                        let tooth = q + dir * if j % 2 == 0 { 0.439 } else { 318. / 1000. };
                        let shoulder = q + dir * 0.211;
                        self.quad(
                            [
                                q + dir * 0.044,
                                shoulder + tangent,
                                tooth,
                                shoulder - tangent,
                            ],
                            STONE,
                        );
                    }
                } else {
                    for j in -1..=1 {
                        self.block(
                            tile + Z * (j as f32 * 0.504),
                            vec3(0.861, 0.027, 0.465),
                            0x03_788471,
                        );
                    }
                }
                let p = slab.position + Y * 0.024 + X * (side * (slab.size.x * 0.5 - 0.24));
                for dx in [-0.18, 0.18] {
                    self.block(p + X * dx, vec3(0.032, 0.006, slab.size.z - 0.02), BRASS);
                }
                for j in 0..5 {
                    let q = p + Z * ((j - 2) as f32 * 0.37);
                    let (u, v) = (X * 0.134, Z * 0.17);
                    self.quad([q + v, q + u, q - v, q - u], 0x03_324e4d);
                    self.quad(
                        [q + v * 0.74, q + u * 0.74, q - v * 0.74, q - u * 0.74]
                            .map(|a| a + Y * 0.003),
                        if j % 2 == 0 { 0x03_bacba8 } else { BRASS },
                    );
                }
            }
        }
        // Stairs start beyond the hero's limit. A projecting plinth supports
        // the sanctuary where the island ends.
        self.block(
            end - Z * 1.25 - Y * 1.05,
            vec3(11.8, 2.04, 5.2),
            0x03_5b6866,
        );
        for j in 0..6 {
            let y = 0.16 * (j + 1) as f32;
            let q = end + Z * (1.02 - j as f32 * 0.35);
            for i in -4..=4 {
                self.block(
                    q + Y * (y * 0.5 - 0.05) + X * (i as f32 * 1.14),
                    vec3(1.128, y + 0.1, 0.346),
                    [STONE, 0x03_cac2a7, 0x03_9b9985][(i + j + 6) as usize % 3],
                );
            }
        }
        self.block(
            end - Z * 2.24 + Y * 0.45,
            vec3(11.45, 1.02, 2.67),
            0x03_837e71,
        );
        let spring = end - Z * 1.97 + Y * 4.58;
        for side in [-1., 1.] {
            let base = spring + X * (side * 3.12) - Y * 3.62;
            self.votive(end + X * side * 4.78 - Z * 2.34 + Y * 0.96);
            for j in 0..10 {
                let q = base + Y * (j as f32 * 0.362 + 0.18);
                let size = if j == 0 || j == 9 { 1.49 } else { 1.09 };
                self.block(
                    q,
                    vec3(size, 0.359, size),
                    [STONE, 0x03_a5a089, 0x03_c1b598][j % 3],
                );
                self.block(q + Z * (size * 0.5), vec3(0.63, 0.355, 0.1), 0x03_746f60);
                self.block(
                    q + Z * (size * 0.5 + 0.06),
                    vec3(0.47, 0.324, 0.045),
                    0x03_4b6760,
                );
                if j % 3 == 0 {
                    self.block(q + Y * 0.135, vec3(size + 0.08, 0.066, size + 0.08), BRASS);
                }
            }
            // Level sockets sit above the highest riser under each bowl.
            for (z, h) in [(0.76, 0.55), (-0.48, 1.06)] {
                let plinth = end + X * side * 5.15 + Z * z;
                self.block(
                    plinth + Y * (h * 0.5 - 0.04),
                    vec3(1.04, h + 0.08, 1.04),
                    STONE,
                );
                self.votive(plinth + Y * h);
            }
        }
        // Keyed voussoirs with recessed lapis faces, a brass bead and an
        // outer course of individually seated terracotta coping stones.
        for i in 0..33 {
            let angle = (i as f32 + 0.5) * PI / 33.;
            for (lo, hi, z, depth, c) in [
                (
                    2.55,
                    3.69,
                    0.58,
                    1.16,
                    [STONE, 0x03_cac2a7, 0x03_9b9985][i % 3],
                ),
                (2.73, 3.44, 0.61, 0.04, 0x03_3a625e),
                (2.61, 2.68, 0.64, 0.07, BRASS),
                (3.67, 3.87, 0.72, 1.44, 0x08_8a4b3d),
            ] {
                let p = spring + Z * z;
                let (a, b) = (arc(angle - 0.047), arc(angle + 0.047));
                self.span(
                    [p + a * lo, p + a * hi, p + b * hi, p + b * lo],
                    -Z * depth,
                    c,
                );
            }
            let p = spring + arc(angle) * 3.09 + Z * 0.65;
            let (a, b) = (arc(angle) * 0.22, arc(angle + 0.5 * PI) * 0.102);
            self.span(
                [p + a, p + b, p - a, p - b],
                -Z * 0.06,
                if i % 4 == 0 { AMBER } else { BRASS },
            );
        }
        for i in 0..5 {
            let a = spring + arc(PI * (0.3 + i as f32 * 0.1)) * 2.6;
            let b = a - Y * (0.7 + (i % 2) as f32 * 0.48);
            self.bar(a, b, 0.024, BRASS);
            self.drum(b - Y * 0.22, 0.22, 0.105, 0.135, 8, AMBER);
            self.drum(b, 0.12, 0.205, 0.055, 8, BRASS);
        }
    }
    fn road(&mut self, center: Vec3, half: Vec3) {
        let n = (half.z / 1.75).ceil() as usize;
        let step = half.z * 2. / n as f32;
        for side in [-1., 1.] {
            let outward = X * side;
            let start = center + outward * (half.x + 0.28) + Z * half.z;
            for i in 0..n {
                let p = start - Z * (i as f32 * step);
                let mid = p - Z * (step * 0.5);
                self.block(mid - Y * 0.04, vec3(0.53, 0.33, step - 0.01), 0x03_948e82);
                let paint = if i % 4 < 2 { 0x0a_f2e8d0 } else { CORAL };
                self.block(mid + Y * 0.135, vec3(0.51, 0.045, step - 0.014), paint);
                // Zinc folded beam in section, with recessed bolts and
                // tapered amber reflectors facing the approaching driver.
                self.block(p + Y * 0.55, vec3(0.12, 0.87, 0.15), STEEL);
                let rail = p - outward * 0.073;
                for j in 0..6 {
                    let edge = |k: i32| {
                        rail + Y * (0.52 + 0.07 * k as f32)
                            - outward * [0., 0.07, 0.07, 0., 0.07, 0.07, 0.][k as usize]
                    };
                    let (a, b) = (edge(j), edge(j + 1));
                    self.quad(
                        [a, b, b - Z * step, a - Z * step],
                        if j % 3 == 2 { 0x05_667884 } else { ZINC },
                    );
                }
                for y in [0.62, 0.84] {
                    self.block(
                        rail + Y * y - outward * 0.08,
                        vec3(0.03, 0.058, 0.058),
                        STEEL,
                    );
                }
                self.block(p + Y * 0.99, vec3(0.155, 0.109, 0.187), STEEL);
                self.block(p + Y * 0.99 + Z * 0.1, vec3(0.119, 0.073, 0.024), AMBER);
                if i % 5 == 2 {
                    let base = mid + outward * 0.56;
                    self.drum(base, 0.45, 0.19, 0.15, 8, STEEL);
                    self.drum(base + Y * 0.45, 4.46, 0.102, 0.065, 8, ZINC);
                    let neck = base + Y * 4.83;
                    self.bar(neck, neck + Y * 0.56 - outward * 0.39, 0.114, ZINC);
                    let lamp = neck + Y * 0.54 - outward * 0.49;
                    self.block(lamp, vec3(0.56, 0.146, 0.39), STEEL);
                    self.block(lamp - Y * 0.098, vec3(0.45, 0.06, 0.32), AMBER);
                }
            }
            for (z, dir) in [(-16., 1.), (-51., -1.), (-88., 1.), (-112., 1.)] {
                let p = center.with_z(z) + outward * (half.x + 0.755);
                self.block(p + Y * 1.28, vec3(0.087, 2.65, 0.087), ZINC);
                // Turn warning boards partly inward so they read from the centre.
                let u = (X + Z * (side * 0.68)).normalize();
                let normal = u.cross(Y);
                let q = p + Y * 2.18 + normal * 0.113;
                for (w, h, d, c) in [(0.74, 0.62, 0., STEEL), (0.69, 0.57, 0.028, 0x0a_ffc646)] {
                    let b = q + normal * d;
                    self.span(
                        [
                            b - u * w - Y * h,
                            b + u * w - Y * h,
                            b + u * w + Y * h,
                            b - u * w + Y * h,
                        ],
                        -normal * 0.07,
                        c,
                    );
                }
                for j in [-0.27, 0.27] {
                    let tip = q + normal * 0.055 + u * (j + dir * 0.24);
                    for sign in [-1., 1.] {
                        let tail = tip - u * dir * 0.38 + Y * 0.45 * sign;
                        let width = u * dir * 0.216;
                        self.quad([tip, tail, tail - width, tip - width], 0x0a_222d32);
                    }
                }
            }
        }
    }

    fn beacon(&mut self, p: Vec3) {
        for i in 0..15 {
            let a = i as f32 * TAU / 15.;
            let base = p + radial(a) * 1.71;
            self.drum(
                base,
                1.72 + 0.43 * (a * 3.).cos(),
                0.722,
                0.48,
                6,
                [0x03_59616b, 0x03_757e83, 0x03_626369][i % 3],
            );
        }
        self.drum(p, 2.16, 2.08, 1.66, 16, 0x03_596468);
        let foot = p + Y * 2.15;
        self.drum(foot, 0.52, 1.68, 1.645, 24, STONE);
        for i in 0..6 {
            let base = foot + Y * (0.52 + 1.48 * i as f32);
            let r = 1.52 - i as f32 * 0.094;
            self.drum(
                base,
                1.48,
                r,
                r - 0.094,
                32,
                if i % 2 == 0 { WHITE } else { CORAL },
            );
            self.drum(
                base,
                0.066,
                r + 0.033,
                r + 0.035,
                32,
                if i % 2 == 0 { STONE } else { 0x0a_932f2a },
            );
            let out = Z;
            let q = base + out * (r - 0.045) + Y * 0.73;
            self.block(q, vec3(0.448, 0.738, 0.161), WHITE);
            self.block(q + out * 0.083, vec3(0.343, 0.625, 0.045), GLASS);
            self.block(q + out * 0.108, vec3(0.357, 0.048, 0.055), STEEL);
            self.block(q - Y * 0.365, vec3(0.521, 0.082, 0.31), STONE);
        }
        let deck = foot + Y * 9.39;
        self.drum(deck, 0.42, 1.02, 1.535, 24, WHITE);
        self.drum(deck + Y * 0.42, 0.19, 1.59, 1.59, 24, STEEL);
        self.balcony(deck + Y * 0.61, 1.49, 0.82, 24);
        let cage = deck + Y * 0.61;
        self.drum(cage, 0.41, 0.91, 0.91, 16, CORAL);
        for j in 0..12 {
            let a = cage + radial(j as f32 * TAU / 12.) * 0.841;
            self.bar(a + Y * 0.4, a + Y * 1.82, 0.063, STEEL);
            let b = cage + radial((j + 1) as f32 * TAU / 12.) * 0.841;
            self.bar(a + Y * 0.69, b + Y * 0.69, 0.04, BRASS);
        }
        for i in 0..8 {
            self.drum(
                cage + Y * (0.42 + 0.17 * i as f32),
                0.168,
                0.585,
                0.49,
                16,
                AMBER,
            );
        }
        self.drum(cage + Y * 1.78, 0.164, 1.04, 1.04, 16, STEEL);
        self.drum(cage + Y * 1.944, 0.71, 1.12, 0.13, 16, 0x08_b83c2b);
        self.drum(cage + Y * 2.654, 0.79, 0.099, 0.03, 8, BRASS);
    }

    fn pier(&mut self, view: &LabView, center: Vec3, half: Vec3) {
        let Some(sea) = view
            .items
            .iter()
            .find(|v| v.shape == Shape::Box && v.size.x > 100.)
        else {
            return;
        };
        self.beacon(vec3(
            center.x + half.x + 3.4,
            sea.position.y + sea.size.y * 0.5 - 0.14,
            center.z - 6.,
        ));
        for side in [-1., 1.] {
            let outward = X * side;
            let mut posts: Vec<_> = view
                .items
                .iter()
                .filter(|v| {
                    v.shape == Shape::Box
                        && v.color == 0xff8262
                        && (v.position.x - center.x) * side > 0.
                })
                .map(|v| v.position.with_y(center.y))
                .collect();
            posts.sort_by(|a, b| a.z.total_cmp(&b.z));
            for &p in &posts {
                self.drum(p - Y * 2., 2.35, 0.315, 0.297, 10, TIMBER);
                for y in [-0.58, 0.25, 1.31] {
                    self.drum(p + Y * y, 0.112, 0.322, 0.322, 10, STEEL);
                }
                self.drum(p + Y * 1.69, 0.08, 0.292, 0.26, 10, BRASS);
                self.drum(p + Y * 1.77, 0.2, 0.144, 0.144, 10, AMBER);
                self.drum(p + Y * 1.97, 0.107, 0.222, 0.093, 10, STEEL);
            }
            for pair in posts.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                self.bar(a - Y * 1.32, b - Y * 0.28, 0.19, TIMBER);
                self.bar(b - Y * 1.32, a - Y * 0.28, 0.19, TIMBER);
                for j in 0..4 {
                    let p = a.lerp(b, 0.5) + Y * (j as f32 * 0.201 - 0.698) - outward * 0.337;
                    self.block(
                        p,
                        vec3(0.245, 0.19, b.z - a.z - 0.025),
                        [TIMBER, 0x02_966040][j % 2],
                    );
                }
                // Three helical strands on the same catenary approximation.
                for strand in 0..3 {
                    let section = |i: i32| {
                        let t = i as f32 / 24.;
                        let phase = TAU * (t * 4. + strand as f32 / 3.);
                        let q =
                            a.lerp(b, t) + Y * (1.235 - 0.98 * t * (1. - t)) + arc(phase) * 0.043;
                        std::array::from_fn::<_, 5, _>(|k| q + arc(k as f32 * TAU / 5.) * 0.046)
                    };
                    let mut from = section(0);
                    for i in 1..=24 {
                        let to = section(i);
                        for j in 0..5 {
                            let k = (j + 1) % 5;
                            self.quad(
                                [from[j], from[k], to[k], to[j]],
                                [0x02_c69960, 0x02_ae7b49, 0x02_e1b780][strand],
                            );
                        }
                        from = to;
                    }
                }
            }
        }
    }

    fn tower(&mut self, p: Vec3) {
        self.drum(p, 0.62, 3.06, 2.63, 12, STONE);
        self.drum(p + Y * 0.62, 10.3, 2.39, 1.88, 12, WHITE);
        for i in 0..12 {
            let dir = radial(i as f32 * TAU / 12.);
            self.bar(
                p + dir * 2.39 + Y * 0.61,
                p + dir * 1.88 + Y * 10.9,
                0.151,
                0x07_aeafa2,
            );
        }
        for j in 0..4 {
            let q = p + Y * (1.04 + j as f32 * 2.56);
            let r = 2.46 - j as f32 * 0.128;
            self.drum(q, 0.738, r, r - 0.034, 12, GLASS);
            self.drum(q + Y * 0.738, 0.18, r + 0.065, r + 0.065, 12, STEEL);
        }
        let b = p + Y * 10.92;
        for (h, y, r, s, c) in [
            (0., 1.05, 2., 4., WHITE),
            (1.05, 0.35, 4.35, 4.35, STEEL),
            (1.4, 0.72, 3.04, 3.12, WHITE),
            (2.12, 2.65, 3.12, 3.86, GLASS),
            (4.77, 0.42, 4.13, 4.13, STEEL),
            (5.19, 0.43, 4.13, 3.47, WHITE),
            (5.62, 0.97, 1.78, 1.78, STEEL),
        ] {
            self.drum(b + Y * h, y, r, s, 16, c);
        }
        self.balcony(b + Y * 1.4, 4.12, 1.02, 32);
        for i in 0..16 {
            let a = radial(i as f32 * TAU / 16.);
            self.bar(b + Y * 2.1 + a * 3.12, b + Y * 4.78 + a * 3.88, 0.134, ZINC);
            let d = radial((i + 1) as f32 * TAU / 16.);
            self.bar(
                b + Y * 5.42 + a * 3.847,
                b + Y * 5.42 + d * 3.847,
                0.32,
                if i % 2 == 0 { CORAL } else { WHITE },
            );
        }
        for i in -1..=1 {
            let q = b + Y * 6.59 + X * (i as f32 * 1.2);
            let h = if i == 0 { 4.85 } else { 2.28 };
            self.drum(q, h, 0.109, 0.061, 8, ZINC);
            self.drum(q + Y * h, 0.238, 0.125, 0.13, 8, AMBER);
            for j in 0..3 {
                self.block(
                    q + Y * (0.88 + 0.35 * j as f32),
                    vec3(1.125, 0.052, 0.066),
                    STEEL,
                );
            }
        }
    }

    fn hangar(&mut self, foot: Vec3) {
        let p = foot + Y * 3.96;
        for side in [-1., 1.] {
            let sidewall = foot + X * side * 5.48 - Z * 7.5;
            self.block(sidewall + Y * 2., vec3(0.21, 4., 15.), 0x07_9eaead);
            for i in 0..15 {
                let q = sidewall + Z * (7. - i as f32);
                self.block(q + Y * 2., vec3(0.27, 4., 0.07), ZINC);
                self.block(q + Y * 3.18, vec3(0.235, 0.93, 0.83), GLASS);
            }
        }
        for j in 0..24 {
            let end = |i: i32| arc(PI * i as f32 / 24.) * vec3(5.69, 2.56, 1.);
            let (a, b) = (end(j), end(j + 1));
            self.quad(
                [p + a, p + b, p + b - Z * 15., p + a - Z * 15.],
                if j % 3 == 0 { 0x08_6a7b80 } else { 0x08_596d74 },
            );
            self.bar(p + a, p + a - Z * 15., 0.12, ZINC);
            for offset in [0., -15.] {
                let q = p + Z * offset;
                (self.0)([q, q + a, q + b], WHITE);
                self.bar(q + a, q + b, 0.174, STEEL);
            }
        }
        for offset in [-14.86, -0.22] {
            let q = foot + Z * offset;
            self.block(q + Y * 1.981, vec3(10.88, 3.962, 0.14), STEEL);
            for i in 0..12 {
                let panel = q + X * ((i as f32 - 5.5) * 0.876) + Z * 0.096;
                self.block(panel + Y * 1.89, vec3(0.837, 3.78, 0.077), 0x0a_93a9a0);
                self.block(
                    panel + Y * 2.34 + Z * 0.052,
                    vec3(0.698, 0.81, 0.045),
                    GLASS,
                );
                self.block(
                    panel + Y * 0.68 + Z * 0.052,
                    vec3(0.844, 0.35, 0.038),
                    CORAL,
                );
            }
        }
        for j in -3..=3 {
            self.block(
                p + X * (j as f32 * 0.89) + Y * 0.99,
                vec3(0.767, 1.01, 0.14),
                GLASS,
            );
        }
        for j in -2..=2 {
            let lamp = p + X * (j as f32 * 2.);
            self.block(lamp, vec3(0.82, 0.32, 0.39), STEEL);
            self.block(lamp + Z * 0.2, vec3(0.7, 0.18, 0.04), AMBER);
        }
    }

    fn airfield(&mut self, view: &LabView) {
        for runway in view
            .items
            .iter()
            .filter(|v| v.shape == Shape::Box && v.color == 0x36455c)
        {
            let half = runway.size * 0.5;
            let start = runway.position + Z * half.z - Y * half.y;
            if half.z < 50. {
                self.tower(start + X * 20. - Z * 44.);
                self.hangar(start - X * 16.5 - Z * 56.);
            } else {
                self.tower(start - X * 28.5 - Z * 72.);
                for i in 0..2 {
                    self.hangar(start - X * 28.5 - Z * (21. + 18. * i as f32));
                }
            }
            for side in [-1., 1.] {
                let n = (half.z / 4.) as usize;
                for j in 0..=n {
                    let p = start + X * side * (half.x + 0.32)
                        - Z * (j as f32 * 2. * half.z / n as f32);
                    self.drum(p, 0.094, 0.23, 0.196, 8, STEEL);
                    self.drum(p + Y * 0.094, 0.15, 0.135, 0.084, 8, AMBER);
                }
                for end in [0., 1.] {
                    for j in 0..5 {
                        let p = start
                            + Z * ((1. - 2. * end) * (-4.5) - end * 2. * half.z)
                            + X * side * (1.45 + j as f32 * 1.41);
                        self.block(p + Y * 0.049, vec3(0.795, 0.01, 6.4), 0x0a_f6f2d9);
                    }
                }
            }
        }
    }
}

pub(crate) fn emit(game: Game, view: &LabView, mut face: impl FnMut([Vec3; 3], u32)) {
    let Some(ground) = view.items.iter().find(|i| i.shape == Shape::Box) else {
        return;
    };
    let half = ground.size * 0.5;
    let center = ground.position + Y * half.y;
    let mut mesh = Mesh(&mut face);
    match game {
        Game::Hyper => crate::showcase_village::emit(face),
        Game::Adventure => mesh.garden(view, center - Z * half.z),
        Game::Driving => mesh.road(center, half),
        Game::Skating => mesh.pier(view, center, half),
        Game::Flying => mesh.airfield(view),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::showcase::Session;

    #[test]
    fn static_landmarks_clear_routes() {
        for game in Game::ALL {
            let mut session = Session::new(game, true).unwrap();
            let audit = |view: &LabView| {
                let mut total = 0;
                let mut hash = 0xcbf29ce484222325u64;
                emit(game, view, |points, color| {
                    total += 1;
                    let [a, b, c] = points;
                    assert!(a.is_finite() && b.is_finite() && c.is_finite());
                    assert!(
                        (b - a).cross(c - a).length_squared() > 1e-14,
                        "{game:?} {points:?}"
                    );
                    // Hyper adds crop leaves, plaster, brick and lit panes.
                    assert!(
                        matches!(color >> 24, 2 | 3 | 5..=10)
                            || (game == Game::Hyper && matches!(color >> 24, 1 | 24 | 25 | 27)),
                        "{game:?} material {}",
                        color >> 24
                    );
                    for p in points {
                        let outside = match game {
                            Game::Hyper => p.x.abs() >= 2.5 || p.z < -39. || p.y <= 0.12,
                            Game::Adventure => p.z < -17.5 || p.y <= 0.041,
                            Game::Driving => p.x.abs() >= 12.,
                            Game::Skating => p.x.abs() >= 6.,
                            Game::Flying => p.y <= 0.26 || p.x.abs() >= 10.,
                        };
                        assert!(outside, "{game:?} {p:?}");
                        for component in p.to_array() {
                            hash =
                                (hash ^ u64::from(component.to_bits())).wrapping_mul(0x100000001b3);
                        }
                    }
                    hash ^= u64::from(color);
                });
                (total, hash)
            };
            let first = audit(&session.view());
            println!("{game:?} {first:?}");
            let cap = if game == Game::Hyper { 50000 } else { 35000 };
            assert!((10000..=cap).contains(&first.0), "{game:?} {}", first.0);
            for _ in 0..game.replay_ticks() / 2 {
                session.step(Default::default());
            }
            assert_eq!(first, audit(&session.view()));
        }
    }
}
