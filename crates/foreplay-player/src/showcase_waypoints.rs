// SPDX-License-Identifier: MPL-2.0
//! Low-cost site props anchored at the authored ground point. Local +Z is
//! the display face. The trial owns all state, including crop growth.
use bevy_math::{Quat, Vec3, vec3};
use foreplay_player::showcase::{
    Game,
    api::{Item, Shape},
};
use std::f32::consts::{PI, TAU};

const X: Vec3 = Vec3::X;
const Y: Vec3 = Vec3::Y;
const Z: Vec3 = Vec3::Z;
const GOLD: u32 = 0x05_e9a943;
const BRASS: u32 = 0x05_d48933;
const VERDIGRIS: u32 = 0x05_487a71;
const IRON: u32 = 0x05_313c44;
const WOOD: u32 = 0x02_884927;
const OAK: u32 = 0x02_c0864d;
const DARK: u32 = 0x02_49312c;
const ROPE: u32 = 0x0a_f9d48d;
const LIT: u32 = 0x06_ffbe48;
const STONE: u32 = 0x03_a88c75;
const TEAL: u32 = 0x0a_1c7066;
const INK: u32 = 0x0a_263347;
const VERMILION: u32 = 0x0a_d34829;
const WHITE: u32 = 0x0a_fff1c4;

fn arc(angle: f32) -> Vec3 {
    X * angle.cos() - Z * angle.sin()
}

struct Mesh<'a>(&'a mut dyn FnMut([Vec3; 3], u32));
impl Mesh<'_> {
    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: u32) {
        (self.0)([a, b, c], color);
        (self.0)([a, c, d], color);
    }
    fn prism(&mut self, p: Vec3, x: Vec3, y: Vec3, z: Vec3, col: u32) {
        for (u, v, w) in [(x, y, z), (z, x, y), (y, z, x)] {
            self.quad(
                p + w - u - v,
                p + w + u - v,
                p + w + u + v,
                p + w - u + v,
                col,
            );
            self.quad(
                p - w + u - v,
                p - w - u - v,
                p - w - u + v,
                p - w + u + v,
                col,
            );
        }
    }
    fn block(&mut self, p: Vec3, size: Vec3, col: u32) {
        self.prism(p, X * size.x * 0.5, Y * size.y * 0.5, Z * size.z * 0.5, col);
    }
    fn rod(&mut self, a: Vec3, b: Vec3, width: f32, col: u32) {
        let n = (b - a).normalize();
        let u = n.any_orthonormal_vector() * (width * 0.5);
        self.prism((a + b) * 0.5, u, n.cross(u), (b - a) * 0.5, col);
    }
    fn turn(&mut self, p: Vec3, r: f32, top: f32, h: f32, n: usize, col: u32) {
        let q = p + Y * h;
        for i in 0..n {
            let a = arc(i as f32 * TAU / n as f32);
            let b = arc((i + 1) as f32 * TAU / n as f32);
            self.quad(p + a * r, p + b * r, q + b * top, q + a * top, col);
            if i > 0 && i + 1 < n {
                (self.0)([p + X * r, p + b * r, p + a * r], col);
                (self.0)([q + X * top, q + a * top, q + b * top], col);
            }
        }
    }
    fn jewel(&mut self, p: Vec3, r: f32, h: f32, col: u32) {
        for i in 0..5 {
            let a = p + arc(i as f32 * TAU / 5.) * r;
            let b = p + arc((i + 1) as f32 * TAU / 5.) * r;
            (self.0)([a, b, p + Y * h], col);
            (self.0)([a, p - Y * h, b], GOLD);
        }
    }

    fn herald(&mut self, t: f32) {
        let lift = 0.018 * (t * 2.4).sin();
        let skin = 0x0a_b9754c;
        for s in [-1., 1.] {
            self.block(vec3(s * 0.127, 0.092, 0.04), vec3(0.162, 0.184, 0.29), DARK);
            self.rod(
                vec3(s * 0.127, 0.17, 0.),
                vec3(s * 0.107, 0.62, 0.),
                0.15,
                INK,
            );
            self.block(vec3(s * 0.125, 0.284, 0.), vec3(0.172, 0.055, 0.182), BRASS);
        }
        self.turn(Y * 0.43, 0.309, 0.197, 0.47, 8, TEAL);
        self.turn(Y * 0.44, 0.316, 0.305, 0.049, 6, GOLD);
        self.turn(Y * 0.83, 0.22, 0.284, 0.503 + lift, 8, TEAL);
        self.turn(Y * 0.86, 0.238, 0.238, 0.082, 6, DARK);
        let p = Y * (1.32 + lift);
        self.turn(p - Y * 0.068, 0.324, 0.144, 0.162, 8, VERMILION);
        self.turn(p + Y * 0.06, 0.147, 0.198, 0.285, 8, skin);
        self.turn(p + Y * 0.295, 0.203, 0.215, 0.096, 8, DARK);
        self.turn(p + Y * 0.365, 0.308, 0.344, 0.062, 8, INK);
        self.turn(p + Y * 0.427, 0.245, 0.184, 0.142, 8, TEAL);
        self.turn(p + Y * 0.43, 0.251, 0.235, 0.051, 8, GOLD);
        self.jewel(p + vec3(0.13, 0.607, 0.), 0.093, 0.157, VERMILION);
        for s in [-1., 1.] {
            self.block(
                p + vec3(s * 0.068, 0.221, 0.171),
                vec3(0.04, 0.042, 0.041),
                INK,
            );
            self.rod(
                p + vec3(s * 0.271, -0.058, 0.),
                p + vec3(s * 0.315, -0.346, 0.13),
                0.134,
                INK,
            );
            self.rod(
                p + vec3(s * 0.315, -0.346, 0.13),
                p + vec3(s * 0.231, -0.202, 0.354),
                0.12,
                OAK,
            );
            self.block(p + vec3(s * 0.236, -0.195, 0.358), Vec3::splat(0.122), skin);
        }
        // Illuminated scroll with turned edges and a red seal.
        self.block(p + vec3(0., -0.124, 0.405), vec3(0.462, 0.38, 0.031), WHITE);
        for side in [-1., 1.] {
            self.block(
                p + vec3(side * 0.22, -0.124, 0.41),
                vec3(0.052, 0.438, 0.06),
                GOLD,
            );
        }
        for i in 0..3 {
            self.block(
                p + vec3(0., -0.05 - i as f32 * 0.052, 0.426),
                vec3(0.239, 0.016, 0.018),
                OAK,
            );
        }
        self.block(p + vec3(0., -0.247, 0.434), Vec3::splat(0.072), VERMILION);
        self.jewel(p + Y * (1.028 + 0.058 * (2.47 * t).sin()), 0.119, 0.21, LIT);
    }

    fn basket(&mut self) {
        self.turn(Vec3::ZERO, 0.338, 0.47, 0.581, 10, OAK);
        for i in 0..4 {
            let r = 0.35 + i as f32 * 0.04;
            self.turn(
                Y * (0.032 + i as f32 * 0.165),
                r,
                r + 0.012,
                0.059,
                10,
                WOOD,
            );
        }
        for i in 0..10 {
            let d = arc(i as f32 * TAU / 10.);
            self.rod(d * 0.341 + Y * 0.047, d * 0.47 + Y * 0.565, 0.03, ROPE);
        }
        for i in 0..6 {
            let d = arc(i as f32 * 2.413);
            self.rod(
                d * 0.133 + Y * 0.517,
                d * 0.39 + Y * (0.76 + 0.114 * (i % 3) as f32),
                0.113,
                [DARK, WOOD, 0x02_e0b36e][i % 3],
            );
        }
        for side in [-1., 1.] {
            self.rod(
                X * 0.42 * side + Y * 0.577,
                X * 0.228 * side + Y * 1.152,
                0.057,
                WOOD,
            );
        }
        self.block(Y * 1.152, vec3(0.496, 0.086, 0.081), ROPE);
    }

    fn net(&mut self, t: f32) {
        for side in [-1., 1.] {
            self.turn(X * 0.674 * side, 0.108, 0.068, 1.59, 6, WOOD);
            self.turn(X * 0.674 * side + Y * 1.277, 0.092, 0.092, 0.161, 6, ROPE);
        }
        self.rod(Y * 1.4 - X * 0.824, Y * 1.4 + X * 0.824, 0.079, OAK);
        for i in 0..6 {
            let step = 0.232 * i as f32 - 0.58;
            self.rod(
                X * step + Y * 1.36,
                X * (step * 0.79) + Y * (0.319 + step * step * 0.47),
                0.022,
                ROPE,
            );
            let y = 1.28 - i as f32 * 0.153;
            self.rod(vec3(-0.58, y, 0.), vec3(0.58, y, 0.), 0.021, ROPE);
        }
        for i in 0..3 {
            let p = vec3(
                (i as f32 - 1.) * 0.383,
                0.89 - (i % 2) as f32 * 0.226,
                0.113 + 0.043 * (t * 2. + i as f32).sin(),
            );
            self.jewel(p, 0.116, 0.247, [0x05_4e9ab0, 0x05_b2d9d9, 0x05_e39153][i]);
            (self.0)(
                [
                    p - Y * 0.196,
                    p - X * 0.132 - Y * 0.348,
                    p + X * 0.132 - Y * 0.348,
                ],
                TEAL,
            );
            self.block(p + vec3(0.022, 0.124, 0.066), Vec3::splat(0.04), INK);
        }
    }

    fn chest(&mut self, open: bool, t: f32) {
        self.block(Y * 0.303, vec3(1.07, 0.606, 0.72), WOOD);
        self.block(Y * 0.095, vec3(1.117, 0.118, 0.76), DARK);
        self.block(Y * 0.548, vec3(1.116, 0.089, 0.757), GOLD);
        let hinge = vec3(0., 0.59, -0.36);
        let turn = Quat::from_rotation_x(if open { -1.92 } else { 0. });
        let lid = hinge + turn * vec3(0., 0.135, 0.36);
        self.prism(lid, X * 0.552, turn * Y * 0.134, turn * Z * 0.371, OAK);
        for s in [-1., 1.] {
            let x = X * 0.389 * s;
            self.block(x + Y * (318. / 1000.), vec3(0.104, 0.565, 0.784), IRON);
            self.prism(lid + x, X * 0.058, turn * Y * 0.147, turn * Z * 0.384, GOLD);
        }
        self.block(vec3(0., 0.476, 0.401), vec3(0.23, 0.203, 0.054), BRASS);
        self.block(vec3(0., 0.476, 0.437), vec3(0.052, 0.101, 0.024), IRON);
        if open {
            self.block(Y * 0.609, vec3(0.94, 0.018, 0.56), DARK);
            for i in 0..7 {
                let a = i as f32 * 2.4;
                self.turn(
                    vec3(a.cos() * 0.339, 0.619, a.sin() * 0.177),
                    0.115,
                    0.115,
                    0.064 + 0.04 * a.sin(),
                    7,
                    GOLD,
                );
            }
            self.jewel(
                Y * (0.942 + 0.068 * (t * 3.).sin()),
                0.107,
                0.176,
                0x06_51ffed,
            );
        }
    }

    fn hatch(&mut self, open: bool) {
        self.block(Y * 0.099, vec3(1.59, 0.198, 1.47), IRON);
        self.block(Y * 0.198, vec3(1.37, 0.053, 1.23), 0x0a_181822);
        let turn = Quat::from_rotation_x(if open { -1.79 } else { 0. });
        let p = vec3(0., 0.237, -0.626) + turn * Z * 0.639;
        for i in 0..6 {
            self.prism(
                p + X * ((i as f32 - 2.5) * 0.228),
                X * 0.111,
                turn * Y * 0.059,
                turn * Z * 0.633,
                if i % 2 == 0 { WOOD } else { OAK },
            );
        }
        for s in [-1., 1.] {
            self.prism(
                p + turn * Z * (s * 0.417),
                X * 0.709,
                turn * Y * 0.074,
                turn * Z * 0.065,
                VERDIGRIS,
            );
            if open {
                self.block(
                    vec3(s * 0.362, 0.241, 0.28),
                    vec3(0.066, 0.107, 0.633),
                    BRASS,
                );
            }
        }
        self.prism(
            p + turn * (Y * 0.129 + Z * 0.458),
            X * 0.193,
            turn * Y * 0.071,
            turn * Z * 0.042,
            GOLD,
        );
    }

    fn lamp(&mut self, lit: bool, t: f32) {
        for (h, r, top, dy, ink) in [
            (0., 0.58, 0.49, 0.192, STONE),
            (0.192, 0.463, 0.352, 0.22, VERDIGRIS),
            (0.412, 0.323, 0.231, 0.986, STONE),
            (1.398, 0.252, 0.416, 0.154, GOLD),
            (1.552, 0.461, 0.461, 0.076, IRON),
            (
                1.628,
                0.321,
                0.321,
                0.824,
                if lit { LIT } else { 0x09_395062 },
            ),
            (2.452, 0.472, 0.447, 0.089, GOLD),
            (2.541, 0.516, 0.086, 0.389, VERDIGRIS),
        ] {
            self.turn(Y * h, r, top, dy, 8, ink);
        }
        for i in 0..4 {
            let p = arc(i as f32 * PI * 0.5 + PI * 0.25) * 0.352;
            self.rod(p + Y * 1.607, p + Y * 2.525, 0.063, IRON);
            if lit {
                let phase = t * 1.65 + i as f32 * 1.58;
                self.jewel(
                    arc(phase) * 0.596 + Y * (2.15 + phase.sin() * 0.413),
                    0.037,
                    0.098,
                    LIT,
                );
            }
        }
        self.jewel(
            Y * (3.12 + 0.067 * t.sin()),
            0.14,
            0.223,
            if lit { 0x06_fff589 } else { GOLD },
        );
    }

    fn crop(&mut self, growth: f32, t: f32) {
        self.turn(Vec3::ZERO, 0.59, 0.503, 0.165, 10, 0x03_6e4230);
        for i in 0..5 {
            let d = arc(i as f32 * 2.4);
            let p = d * (if i == 0 { 0. } else { 0.32 }) + Y * 0.155;
            let scale = if i == 0 { 1. } else { 0.725 };
            let head = p
                + Y * ((0.202 + 0.659 * growth) * scale)
                + X * ((t * 2.1 + i as f32).sin() * growth * 0.069);
            self.rod(p, head, 0.023, TEAL);
            for j in 0..4 {
                let v = arc(j as f32 * 2.394 + i as f32) * scale;
                let base = p.lerp(head, 0.22 + j as f32 * 0.16);
                let mid = base + v * (0.099 + growth * 0.079) + Y * 0.055;
                let side = Y.cross(v) * 0.065;
                let tip = base + v * (0.17 + growth * 0.147) + Y * 0.086;
                self.quad(
                    base,
                    mid - side,
                    tip,
                    mid + side,
                    if j % 2 == 0 { 0x01_84b734 } else { 0x01_438143 },
                );
            }
            if growth > 0.59 {
                self.jewel(
                    head,
                    0.127 * scale,
                    0.157 * scale,
                    if i % 2 == 0 { VERMILION } else { GOLD },
                );
            }
        }
    }
}

pub(crate) fn emit(
    game: Game,
    item: &Item,
    time: f32,
    mut push: impl FnMut([Vec3; 3], u32),
) -> bool {
    if game != Game::Hyper || item.shape != Shape::Crystal {
        return false;
    }
    let mut out =
        |points: [Vec3; 3], color| push(points.map(|p| item.position + item.rotation * p), color);
    let mut m = Mesh(&mut out);
    match item.color {
        0xffda61 => m.herald(time),
        0xd8a864 => m.basket(),
        0x51becc => m.net(time),
        0xad6035 | 0xf6bf52 => m.chest(item.color == 0xf6bf52, time),
        0x765747 | 0x416356 => m.hatch(item.color == 0x416356),
        0x608499 | 0xff9c38 => m.lamp(item.color == 0xff9c38, time),
        0x68bf57 => m.crop(item.size.y.clamp(0., 1.), time),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(ink: u32, growth: f32) -> (usize, f32, usize) {
        let origin = vec3(3.2, 4.1, -9.);
        let item = Item::new(Shape::Crystal, origin, vec3(1., growth, 1.), ink)
            .rotated(Quat::from_rotation_y(1.7));
        let mut n = 0;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut glow = 0;
        assert!(emit(Game::Hyper, &item, 2.37, |tri, c| {
            n += 1;
            if c >> 24 == 6 {
                glow += 1;
            }
            let [a, b, c] = tri;
            assert!(
                (b - a).cross(c - a).length_squared() > 1e-15,
                "{ink:x} {tri:?}"
            );
            for p in tri {
                assert!(p.is_finite());
                lo = lo.min(p.y - origin.y);
                hi = hi.max(p.y - origin.y);
            }
        }));
        assert!(lo.abs() < 0.001 && hi > 0.2, "{ink:x} {lo} {hi}");
        assert!(n < 540, "{ink:x} {n}");
        (n, hi, glow)
    }

    #[test]
    fn grounded_dynamic_sites_have_distinct_states() {
        for ink in [0xffda61, 0xd8a864, 0x51becc] {
            check(ink, 1.);
        }
        assert!(check(0xf6bf52, 1.).1 > check(0xad6035, 1.).1);
        assert!(check(0x416356, 1.).1 > check(0x765747, 1.).1);
        assert!(check(0xff9c38, 1.).2 > check(0x608499, 1.).2);
        assert!(check(0x68bf57, 1.).1 > check(0x68bf57, 0.).1 + 0.5);
    }

    #[test]
    fn ordinary_items_keep_their_normal_render_path() {
        for (game, shape, color) in [
            (Game::Adventure, Shape::Crystal, 0xffda61),
            (Game::Hyper, Shape::Crystal, 0xffffff),
            (Game::Hyper, Shape::Box, 0xffda61),
        ] {
            let item = Item::new(shape, Vec3::ZERO, Vec3::ONE, color);
            assert!(!emit(game, &item, 0., |_, _| panic!()));
        }
    }
}
