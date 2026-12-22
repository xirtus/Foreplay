// SPDX-License-Identifier: MPL-2.0
//! Original layered paper-cut landscape, drawn directly at swapchain resolution.
use super::game::*;
use egui::{Align2, Color32, FontId, Mesh, Painter, Pos2, Rect, Shape, Stroke, Vec2, pos2, vec2};
use std::f32::consts::TAU;

const INK: u32 = 0x101c30;
const SEA: u32 = 0x132d42;
const AQUA: u32 = 0x86f7d9;
const WARM: u32 = 0xffcc72;
const WHITE: u32 = 0xfff6dd;
const FLOOR: f32 = 527.;
const S: f32 = 48.;
fn x(m: f32) -> f32 {
    62. + S * m
}
fn mix(c: u32) -> Color32 {
    Color32::from_rgb((c >> 16) as u8, (c >> 8) as u8, c as u8)
}
fn seed(mut n: u32) -> f32 {
    n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
    n = (n ^ (n >> 15)).wrapping_mul(0x846ca68b);
    (n ^ (n >> 16)) as f32 / u32::MAX as f32
}
pub fn fonts(ctx: &egui::Context) {
    let mut f = egui::FontDefinitions::default();
    f.font_data.insert(
        "relay".into(),
        egui::FontData::from_static(include_bytes!("../../assets/geist/Geist-SemiBold.ttf")).into(),
    );
    f.families
        .get_mut(&egui::FontFamily::Proportional)
        .unwrap()
        .insert(0, "relay".into());
    ctx.set_fonts(f);
}
struct Art {
    p: Painter,
    o: Vec2,
}
impl Art {
    fn pt(&self, x: f32, y: f32) -> Pos2 {
        pos2(x, y) + self.o
    }
    fn fill(&self, x: f32, y: f32, w: f32, h: f32, r: u8, c: u32) {
        self.p
            .rect_filled(Rect::from_min_size(self.pt(x, y), vec2(w, h)), r, mix(c));
    }
    fn gradient(&self, x: f32, y: f32, w: f32, h: f32, a: u32, b: u32) {
        let mut m = Mesh::default();
        for (u, v, c) in [(x, y, a), (x + w, y, a), (x + w, y + h, b), (x, y + h, b)] {
            m.colored_vertex(self.pt(u, v), mix(c));
        }
        m.add_triangle(0, 1, 2);
        m.add_triangle(0, 2, 3);
        self.p.add(m);
    }
    fn line(&self, a: (f32, f32), b: (f32, f32), w: f32, c: u32) {
        self.p.line_segment(
            [self.pt(a.0, a.1), self.pt(b.0, b.1)],
            Stroke::new(w, mix(c)),
        );
    }
    fn poly(&self, v: &[(f32, f32)], c: u32) {
        self.p.add(Shape::convex_polygon(
            v.iter().map(|&(x, y)| self.pt(x, y)).collect(),
            mix(c),
            Stroke::NONE,
        ));
    }
    fn dot(&self, x: f32, y: f32, r: f32, c: u32) {
        self.p.circle_filled(self.pt(x, y), r, mix(c));
    }
    fn glow(&self, x: f32, y: f32, r: f32, c: u32) {
        for i in 1..=9 {
            self.p.circle_filled(
                self.pt(x, y),
                i as f32 * r / 9.,
                mix(c).gamma_multiply(0.065),
            );
        }
    }
    fn label(&self, x: f32, y: f32, size: f32, c: u32, text: &str) {
        self.p.text(
            self.pt(x, y),
            Align2::CENTER_CENTER,
            text,
            FontId::proportional(size),
            mix(c),
        );
    }
    fn arc(&self, x: f32, y: f32, r: f32, v: f32, color: u32) {
        let points = (0..=48)
            .map(|i| {
                let a = TAU * (i as f32 / 48. * v - 0.25);
                self.pt(x + a.cos() * r, y + a.sin() * r)
            })
            .collect();
        self.p.add(Shape::line(points, Stroke::new(3., mix(color))));
    }
    fn sky(&self, t: f32) {
        self.gradient(0., 0., 1280., 226., 0x353463, 0xf1807e);
        self.gradient(0., 226., 1280., 180., 0xf1807e, 0xffdf96);
        for i in 1..80 {
            let x = seed(i) * 1280.;
            let y = seed(i + 100) * 140.;
            self.dot(x, y, 0.4 + seed(i + 500) * 0.8, 0xfbd8bf);
        }
        let sun = 432.;
        self.glow(sun, 297., 174., 0xffb458);
        self.dot(sun, 297., 69., 0xffe8a2);
        self.dot(sun, 297., 60., 0xfff9d6);
        for i in 1..23 {
            let x = (seed(i + 132) * 1650. - t * 2.).rem_euclid(1650.) - 180.;
            let y = 110. + seed(i + 90) * 160.;
            let w = seed(i + 163) * 130. + 35.;
            self.poly(
                &[
                    (x - w, y),
                    (x + 0.2 * w, y - 10.),
                    (x + w, y),
                    (x + 0.3 * w, y + 2.),
                ],
                if y < 160. { 0xb77991 } else { 0xf7a889 },
            );
            self.line((x - w * 0.6, y + 6.), (x + 0.6 * w, y + 6.), 1., 0xfac09a);
        }
        for i in 0..7 {
            let x = 500. + i as f32 * 26. + t * 6.;
            let y = 166. + seed(i) * 54.;
            let wing = (5. * t + i as f32).sin() * 4.;
            self.line((x - 7., y - wing), (x, y + 2.), 1.8, 0x5f415c);
            self.line((x + 7., y - wing), (x, y + 2.), 1.8, 0x5f415c);
        }
        for layer in 0..3 {
            let c = [0xcc7b79, 0x995c72, 0x674567][layer];
            for i in 0..18 {
                let n = i + 100 * layer as u32;
                let x = i as f32 * 84. - 50.;
                let y = 304. + layer as f32 * 32. - seed(n + 196) * 75. + (x * 0.018).sin() * 30.;
                self.poly(
                    &[
                        (x - 190., 406.),
                        (x, y),
                        (x + 45., y + 15.),
                        (x + 200., 406.),
                    ],
                    c,
                );
            }
        }
        // Harbour district with sloped roofs, cupolas and a distant beacon.
        for i in 0..62 {
            let x = seed(i + 340) * 1180.;
            let y = 367. - seed(i + 377) * 46. + 16. * (x * 0.026).sin();
            let w = seed(i + 777) * 26. + 15.;
            self.fill(x, y, w, 406. - y, 0, 0x73445d);
            self.poly(
                &[(x - 4., y), (x + w * 0.48, y - 12.), (x + w + 3., y)],
                0x533755,
            );
            self.fill(x + 3., y + 6., 4., 6., 1, 0xec956c);
            if i % 3 == 0 {
                self.fill(x + 13., y + 6., 3., 6., 1, WARM);
            }
        }
        self.poly(
            &[(128., 363.), (141., 219.), (163., 219.), (178., 363.)],
            0x543755,
        );
        self.poly(
            &[(128., 363.), (141., 219.), (149., 219.), (145., 363.)],
            0x946171,
        );
        self.fill(135., 200., 34., 20., 1, 0x58334b);
        self.fill(140., 204., 24., 13., 1, 0xffdf9a);
        self.line((152., 202.), (152., 220.), 2., 0x58334b);
        self.poly(&[(126., 200.), (152., 178.), (178., 200.)], 0x57314b);
        self.line((152., 179.), (152., 165.), 2., 0x57314b);
        self.glow(151., 210., 40., WARM);
        self.gradient(0., 406., 1280., 314., 0xec9c80, 0x183048);
        self.gradient(0., 495., 1280., 225., 0x755476, 0x101d31);
        for i in 0..420 {
            let y = 406. + seed(i + 73) * 260.;
            let x = 1280. * seed(i + 700) + 8. * (t + i as f32).sin();
            let w = seed(i + 920) * 40. + 4.;
            let c = if (x - sun).abs() < 40. + seed(i + 71) * 60. && y < 516. {
                0xffcc83
            } else if y < 492. {
                0xab667b
            } else if y < 555. {
                0x785577
            } else {
                0x39405c
            };
            self.line((x, y), (x + w, y), 0.7 + seed(i + 12) * 2., c);
        }
        for i in 0..3 {
            let x = 60. + i as f32 * 225. + 4. * t;
            let y = 434. + i as f32 * 17. + (2. * t).sin() * 1.6;
            self.poly(
                &[
                    (x - 33., y),
                    (x + 31., y),
                    (x + 22., y + 8.),
                    (x - 21., y + 8.),
                ],
                0x402f50,
            );
            self.line((x, y), (x, y - 65.), 2., 0x493951);
            self.poly(
                &[(x + 3., y - 6.), (x + 3., y - 62.), (x + 27., y - 6.)],
                0xffd191,
            );
            self.poly(
                &[(x - 3., y - 6.), (x - 24., y - 6.), (x - 3., y - 40.)],
                0xc67e74,
            );
        }
    }

    fn scenery(&self, t: f32, g: &Game) {
        let wall = x(WALL);
        let top = FLOOR - HEIGHT * S;
        self.gradient(wall, top, 1280. - wall, 720. - top, 0x3e3955, INK);
        for i in 0..11 {
            let u = wall + i as f32 * 60.;
            let d = 390. + seed(i + 7) * 190.;
            self.poly(
                &[(u, top), (u + 44., top), (u + 54., d - 18.), (u + 10., d)],
                0x52415b,
            );
            self.poly(
                &[(u + 44., top), (u + 55., top), (u + 54., d - 18.)],
                0x805467,
            );
            self.line((u + 4., top + 55.), (u + 14., d - 30.), 3., 0x36334e);
        }
        for i in 0..16 {
            let u = wall + 40. * i as f32;
            self.fill(u, top, 38., 19., 1, 0xb07766);
            self.fill(u, top + 4., 38., 12., 1, 0x694359);
            if i % 3 == 0 {
                for j in 1..10 {
                    self.dot(
                        u - 5. + (j as f32 * 2.).sin() * 3.,
                        top + 3. + j as f32 * 5.,
                        3.5,
                        0x38605a,
                    );
                }
            }
        }
        // Drainage arches and tide gauges on the seawall.
        for (i, u) in [817., 974., 1131.].into_iter().enumerate() {
            for (radius, c) in [
                (61., 0x342c45),
                (54., 0x866065),
                (48., 0x392e49),
                (43., 0x1e243d),
            ] {
                self.dot(u, 454., radius, c);
                self.fill(u - radius, 454., 2. * radius, 150., 0, c);
            }
            for j in 0..9 {
                let a = TAU * (0.5 + j as f32 / 16.);
                self.line(
                    (u + 48. * a.cos(), 454. + 48. * a.sin()),
                    (u + 55. * a.cos(), 454. + 55. * a.sin()),
                    2.,
                    0x49384c,
                );
            }
            self.fill(u - 10., 387., 20., 22., 3, 0xa36d5d);
            self.fill(u - 8., 387., 16., 3., 0, 0xe59a67);
            for j in -3..=3 {
                let dx = j as f32 * 11.;
                self.line(
                    (u + dx, 455. - (42. * 42. - dx * dx).sqrt()),
                    (u + dx, 579.),
                    3.,
                    0x48435a,
                );
            }
            let tint = if i < (g.round.scores()[0] as usize) {
                AQUA
            } else {
                0xaa6e64
            };
            self.line((u, 413.), (u, 450.), 2., 0x906365);
            self.glow(u, 462., 37., tint);
            self.poly(
                &[(u - 9., 462.), (u, 448.), (u + 9., 462.), (u, 476.)],
                tint,
            );
            for j in 0..8 {
                let a = seed(31 * j) * 53. - 30.;
                self.line(
                    (u + a, 536. + j as f32 * 5.),
                    (
                        u + a + 11. + 5. * (t + j as f32).sin(),
                        536. + j as f32 * 5.,
                    ),
                    1.5,
                    0x6b5367,
                );
            }
        }
        // A timber quay and angled braces.
        for i in 0..8 {
            let u = 16. + i as f32 * 93.;
            self.line((u, FLOOR + 69.), (u + 80., FLOOR + 17.), 12., 0x33233c);
            self.fill(u, FLOOR + 8., 21., 157., 1, INK);
            self.fill(u, FLOOR + 14., 6., 111., 0, 0x51344b);
            for j in 0..3 {
                self.fill(u - 2., FLOOR + 31. + j as f32 * 4., 24., 2., 1, 0x996555);
            }
        }
        self.fill(0., FLOOR, wall + 5., 26., 0, 0x302039);
        for i in 0..20 {
            self.fill(i as f32 * 35., FLOOR, 34., 12., 1, 0x9d5e59);
        }
        self.line((0., FLOOR), (wall, FLOOR), 4., 0xf7b77c);
        self.line((wall, top), (1280., top), 4., 0xffd791);
        // Brass ladder.
        let step = S * g.kit.ladder.rung;
        for side in [-1., 1.] {
            self.fill(
                wall - 16. + side * 17.,
                top - 16.,
                6.,
                FLOOR - top + 20.,
                2,
                0x5a3847,
            );
            self.fill(
                wall - 16. + side * 17.,
                top - 16.,
                2.,
                FLOOR - top + 20.,
                1,
                WARM,
            );
        }
        for i in 0..=(HEIGHT / g.kit.ladder.rung) as i32 {
            let v = FLOOR - i as f32 * step;
            self.fill(wall - 30., v, 34., 5., 1, 0x5d3740);
            self.fill(wall - 30., v, 34., 2., 1, WARM);
        }
        for at in WIND {
            let u = x(at);
            self.line((u, FLOOR), (u, FLOOR - 123.), 4., 0x493146);
            self.dot(u, FLOOR - 125., 5., WARM);
            self.poly(
                &[
                    (u, FLOOR - 118.),
                    (u - 54., FLOOR - 109. + 4. * (t * 5.).sin()),
                    (u, FLOOR - 93.),
                ],
                0xe34c45,
            );
            self.line((u - 10., FLOOR - 114.), (u - 10., FLOOR - 97.), 3., WHITE);
        }
        for i in 0..23 {
            let u = x(WIND[1]) - ((t * 166. + seed(i + 77) * 124.).rem_euclid(155.));
            let v = FLOOR - 14. - seed(i + 53) * 95.;
            self.line(
                (u, v),
                (u + 10. + seed(i + 20) * 32., v - 3.),
                1.5,
                0xffdfa9,
            );
        }
        // Cypress and foreground vegetation.
        for (u, v, h) in [
            (41., FLOOR, 227.),
            (7., FLOOR, 178.),
            (1223., top, 195.),
            (1264., top, 160.),
            (1153., top, 108.),
        ] {
            self.fill(u - 4., v - h, 8., h, 1, 0x332a42);
            for i in 0..7 {
                let b = v - h + 24. + i as f32 * h * 0.124;
                let w = h * (0.05 + i as f32 * 0.028);
                self.poly(
                    &[
                        (u - w, b),
                        (u, h.mul_add(-0.26, b)),
                        (u + w, b - 4.),
                        (u, b + 6.),
                    ],
                    0x183344,
                );
                self.poly(&[(u - w, b), (u, b - h * 0.26), (u - 3., b - 9.)], 0x2d5d5a);
            }
        }
        for i in 0..93 {
            let u = 1270. * seed(i + 450);
            let v = 630. + seed(i + 342) * 80.;
            self.poly(
                &[
                    (u - 62., 720.),
                    (u - 31., v),
                    (u + 17., v - 25.),
                    (u + 53., v + 8.),
                    (u + 88., 720.),
                ],
                if i % 4 == 0 { 0x17283b } else { 0x101a2d },
            );
        }
        self.gradient(0., 652., 1280., 68., 0x101a2d, 0x0b1320);
    }
    fn lantern(&self, g: &Game, t: f32) {
        let u = x(BEACON);
        let floor = FLOOR - S * HEIGHT;
        let owner = g.round.points()[0].owner.is_some();
        let fraction = if owner {
            1.
        } else {
            f32::from(g.round.points()[0].elapsed) / f32::from(g.kit.movement.rules().capture_ticks)
        };
        self.line((u - 70., floor - 2.), (u + 70., floor - 2.), 6., AQUA);
        for side in [-1., 1.] {
            let b = u + side * 68.;
            self.line((b, floor), (b, floor - 118.), 10., SEA);
            self.line((b - 3., floor), (b - 3., floor - 118.), 2., 0x52807a);
            for j in 0..3 {
                self.line(
                    (b - 8., floor - 14. - j as f32 * 43.),
                    (b + 8., floor - 14. - j as f32 * 43.),
                    3.,
                    WARM,
                );
            }
            self.line((b, floor - 79.), (b - side * 35., floor - 119.), 8., SEA);
        }
        self.fill(u - 90., floor - 125., 180., 12., 2, INK);
        self.poly(
            &[
                (u - 104., floor - 121.),
                (u, floor - 174.),
                (u + 104., floor - 121.),
            ],
            0x17414b,
        );
        self.poly(
            &[
                (u - 101., floor - 121.),
                (u, floor - 174.),
                (u - 12., floor - 121.),
            ],
            0x31706a,
        );
        for i in -4..=4 {
            self.line(
                (u, floor - 173.),
                (u + i as f32 * 19., floor - 122.),
                1.,
                0x142e3b,
            );
        }
        self.line((u - 103., floor - 120.), (u + 103., floor - 120.), 3., WARM);
        self.line((u, floor - 188.), (u, floor - 73.), 3., INK);
        self.dot(u, floor - 187., 5., WARM);
        let y = floor - 101. + 2. * t.sin();
        let c = if owner { AQUA } else { WARM };
        self.glow(u, y, 70. + 15. * t.sin(), c);
        self.arc(u, y, 29., 1., INK);
        if fraction > 0. {
            self.arc(u, y, 29., fraction, AQUA);
        }
        self.poly(&[(u - 13., y), (u, y - 22.), (u + 13., y), (u, y + 22.)], c);
        self.poly(
            &[(u - 9., y), (u, y - 14.), (u + 6., y), (u, y + 14.)],
            WHITE,
        );
        for i in 0..18 {
            let v = (seed(i + 2) + t * 0.31).fract();
            self.dot(
                u + 120. * (seed(i + 9) - 0.5) + 6. * (i as f32 + t).sin(),
                floor - 4. - v * 125.,
                1. + 1.5 * v,
                c,
            );
        }
    }
    fn runner(&self, g: &Game, t: f32) {
        let u = x(g.position.x);
        let y = FLOOR - S * g.position.y;
        let d = g.facing;
        let run = g.step.sin();
        let ward = g.ward() > 0;
        if ward || g.charge() > 0. {
            self.glow(u, y - 39., 72., AQUA);
            self.arc(u, y - 39., 47., if ward { 1. } else { g.charge() }, AQUA);
        }
        if g.sprint {
            for i in 0..17 {
                let v = y - 9. - seed(i + 56) * 60.;
                self.line(
                    (u - d * (50. + seed(i) * 112.), v),
                    (u - 15. * d, v - 3.),
                    2.,
                    AQUA,
                );
            }
        }
        let foot = |i: usize| {
            if let Some(c) = g.climb {
                let p = c.pose();
                let boot = p.boots[i];
                return (
                    u + ((x(boot.x) - u) * p.weight),
                    y - (boot.y - p.feet.y) * S * p.weight,
                );
            }
            (u + ((i as f32 * 2. - 1.) * (8. + run * 6.)), y - 4.)
        };
        let head = u + if g.sprint { 16. * d } else { 0. };
        for i in 0..2 {
            let c = if i == 1 { 0x152742 } else { 0x2d4960 };
            let a = foot(i);
            let knee = (u + if i == 0 { 6. } else { -4. }, y - 18.);
            self.line((u, y - 35.), knee, 9., c);
            self.line(knee, a, 8., c);
            self.line(a, (a.0 + d * 6., a.1), 7., INK);
        }
        self.poly(
            &[
                (u - 14., y - 28.),
                (head - 8., y - 58.),
                (head + 7., y - 58.),
                (u + 13., y - 28.),
            ],
            0x085064,
        );
        self.poly(
            &[
                (u - 11., y - 38.),
                (head - 6., y - 57.),
                (head + 3., y - 57.),
                (u + 2., y - 34.),
            ],
            0x1a9691,
        );
        let hand = if let Some(c) = g.climb {
            let p = c.pose();
            let rest = (head + d * 15., y - 38.);
            (
                rest.0 + (x(p.hands[0].x) - rest.0) * p.weight,
                rest.1 + (y - S * (p.hands[0].y - p.feet.y) - rest.1) * p.weight,
            )
        } else {
            (head + d * 20., y - if g.charge() > 0. { 63. } else { 38. })
        };
        self.line((head, y - 51.), hand, 7., SEA);
        self.dot(hand.0, hand.1, 4.5, 0xffc587);
        self.dot(head, y - 64., 12., INK);
        self.dot(head + d * 4., y - 62., 8.5, 0xffbb80);
        self.dot(head + d * 7., y - 63., 1.6, INK);
        self.poly(
            &[
                (head - 15., y - 64.),
                (head - 7., y - 78.),
                (head + 6., y - 78.),
                (head + 13., y - 66.),
            ],
            0x143244,
        );
        self.line((head - 12., y - 66.), (head + 14., y - 67.), 3., 0x37918e);
        self.line((head - 9., y - 54.), (head + 9., y - 54.), 6., 0xff6c44);
        self.poly(
            &[
                (head, y - 57.),
                (head - d * 41., y - 49. + 6. * (t * 7.).sin()),
                (head - d * 37., y - 39. + 6. * (t * 7.).sin()),
                (head, y - 51.),
            ],
            0xe74936,
        );
        if g.climb.is_none() {
            self.line(hand, (hand.0, hand.1 + 10.), 2., INK);
            self.fill(hand.0 - 6., hand.1 + 8., 12., 16., 2, INK);
            self.fill(
                hand.0 - 4.,
                hand.1 + 10.,
                8.,
                11.,
                1,
                if ward { AQUA } else { WARM },
            );
            self.glow(hand.0, hand.1 + 15., 24., if ward { AQUA } else { WARM });
        }
    }
    fn hud(&self, g: &Game, paused: bool) {
        self.fill(32., 28., 265., 75., 14, INK);
        self.dot(73., 65., 25., SEA);
        self.poly(&[(61., 65.), (73., 45.), (85., 65.), (73., 85.)], WARM);
        self.poly(&[(68., 65.), (73., 53.), (78., 65.), (73., 77.)], WHITE);
        self.label(190., 55., 23., WHITE, "Lantern Relay");
        self.label(
            187.,
            81.,
            12.,
            AQUA,
            if g.kit.mounted {
                "ARCHIVE    /    03 PROFILES"
            } else {
                "SUNSET     /     EAST QUAY"
            },
        );
        self.fill(985., 28., 263., 75., 14, INK);
        self.label(1030., 51., 12., WARM, "DUSK");
        self.label(
            1030.,
            75.,
            23.,
            WHITE,
            &format!(
                "{:02}.{:01}",
                (RIVAL - g.time) / 60,
                (RIVAL - g.time) % 60 / 6
            ),
        );
        for (i, name) in ["You", "Rival"].iter().enumerate() {
            let y = 53. + i as f32 * 24.;
            self.label(1101., y, 15., WHITE, name);
            for n in 0..3 {
                self.dot(
                    1149. + n as f32 * 32.,
                    y,
                    7.,
                    if n < g.round.scores()[i] {
                        if i == 0 { AQUA } else { WARM }
                    } else {
                        0x47546a
                    },
                );
            }
        }
        self.fill(404., 33., 472., 53., 24, INK);
        self.label(640., 59., 19., WHITE, g.hint());
        self.fill(298., 576., 684., 63., 18, INK);
        let mana = g.book.power();
        let dash =
            1. - f32::from(g.runner.cooldown()) / f32::from(g.kit.movement.rules().cooldown_ticks);
        for (i, (name, fraction, c)) in [
            (
                format!("Dash   {}", if dash == 1. { "ready" } else { "charging" }),
                dash,
                AQUA,
            ),
            (
                format!("Power    {mana} / 100"),
                mana as f32 / 100.,
                0x93acff,
            ),
            (
                if g.ward() > 0 {
                    format!("Light    {}s", g.ward().div_ceil(60))
                } else {
                    format!("Ward    {:.0}%", g.charge() * 100.)
                },
                if g.ward() > 0 { 1. } else { g.charge() },
                WARM,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let u = 420. + i as f32 * 220.;
            self.label(u, 598., 16., WHITE, &name);
            self.fill(u - 88., 615., 176., 6., 3, 0x39445b);
            self.fill(u - 88., 615., 176. * fraction, 6., 3, c);
        }
        self.label(640.,679.,17.,0xe2e6ee,"A D    Move      /      Shift    Dash      /      E    Ladder      /      W S    Climb      /      Space    Ward      /      P    Pause      /      R    Retry");
        if paused || g.status != Status::Running {
            self.fill(375., 257., 530., 149., 24, INK);
            let (title, caption) = if paused {
                ("At rest", "Press P to return")
            } else if g.status == Status::Lit {
                (
                    "The beacon is lit",
                    "Three pulses delivered    /    R to sail again",
                )
            } else {
                (
                    "Night fell first",
                    "R to restart    /    Dash at the first flag",
                )
            };
            self.label(640., 312., 41., WARM, title);
            self.label(640., 364., 19., WHITE, caption);
        }
    }
}

pub fn draw(ui: &egui::Ui, g: &Game, o: Vec2, paused: bool) {
    let rect = Rect::from_min_size(Pos2::ZERO + o, vec2(1280., 720.));
    let a = Art {
        p: ui.painter().with_clip_rect(rect),
        o,
    };
    let t = g.time as f32 / 60.;
    a.sky(t);
    a.scenery(t, g);
    a.lantern(g, t);
    a.runner(g, t);
    a.hud(g, paused);
}
