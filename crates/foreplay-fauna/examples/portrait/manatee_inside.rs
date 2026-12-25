//! The manatee without its hide: muscle, or with its left side opened
//! skeleton, organs, vessels and nerves.
//!
//! What is its own, as the books have it: six bones of the neck, not seven;
//! seventeen in the chest with ribs as heavy and solid as stone; hardly any
//! loins and some twenty five in the tail; slips of hip bone; cheek teeth that
//! move up from behind; a snout that bends down; a small smooth brain; a heart
//! with two tips; lungs as long as its back, flat under the spine, over two
//! midriffs that lie level; and some forty metres of gut. Where each lies is
//! placed after what is told of the kind, not after a dissection. Places are
//! thousandths of its length, 3 mm each, or millimetres of its head.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi::noise;
use crate::hummingbird_inside::{BONE, Clay, MEAT, SOFT};
use crate::trace::Tri;
use crate::whale::Swim;
use crate::whale_inside::{Band, IVORY, RED, SINEW, laid};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::manatee::{ARM, SIGHT, arm, far, head, trunk, unhead};
use foreplay_fauna::shape::{both, cut, egg, flow, join, limb, nets};
use std::f32::consts::{PI, TAU};

/// From here back it is whole when its side is opened.
const TAIL: f32 = 715.0;

struct Frame<'a> {
    swim: Swim,
    c: Clay<'a>,
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

/// The trunk `deep` under the skin on its left, `a` from belly 0 to back 1.
fn wall(x: f32, a: f32, deep: f32) -> Vec3 {
    let [high, wide, mid] = trunk(x * 0.001).map(|v| v * 1000.0);
    let (s, c) = ((a - 0.5) * PI).sin_cos();
    vec3(
        x,
        mid + (high - deep).max(0.4 * high) * s,
        (wide - deep).max(0.4 * wide) * c,
    )
}

/// The line of its spine: high under the back, in the middle of the tail.
fn chord(x: f32) -> f32 {
    let [high, _, mid] = trunk(x * 0.001).map(|v| v * 1000.0);
    mid + high * (0.42 - 0.34 * smooth(620.0, 860.0, x)) - 6.0 * smooth(170.0, 120.0, x)
}

pub fn build(tris: &mut Vec<Tri>, swim: Swim, deep: bool) {
    let mut f = Frame {
        swim,
        c: Clay { tris, mm: 0.001 },
    };
    f.spine();
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        f.ribs(s, open);
        f.mouth(s);
        f.muscles(s, open);
        f.flipper(s, open);
    }
    f.skull();
    f.hide_of_meat(deep);
    if deep {
        f.organs();
        f.vessels();
        f.nerves();
    }
}

/// The skull without its lower jaw, in the millimetres of the head: a small
/// case for the brain, broad cheeks that flare under the eye, a nose open to
/// the sky, and a heavy snout bent down.
fn cranium(q: Vec3) -> f32 {
    let m = both(q);
    let mut d = egg(m - vec3(-84.0, 10.0, 12.0), vec3(64.0, 36.0, 34.0));
    d = join(
        d,
        egg(m - vec3(-136.0, -8.0, 16.0), vec3(20.0, 42.0, 46.0)),
        16.0,
    );
    d = join(
        d,
        egg(m - vec3(-152.0, -34.0, 19.0), vec3(13.0, 14.0, 12.0)),
        7.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(-96.0, -40.0, 30.0),
            vec3(-40.0, -58.0, 20.0),
            17.0,
            15.0,
        ),
        12.0,
    );
    // The upper jaw, and the snout before it.
    d = join(
        d,
        limb(
            m,
            vec3(-50.0, -30.0, 14.0),
            vec3(48.0, -40.0, 16.0),
            26.0,
            25.0,
        ),
        16.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(40.0, -38.0, 14.0),
            vec3(128.0, -62.0, 8.0),
            24.0,
            17.0,
        ),
        14.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(120.0, -58.0, 8.0),
            vec3(164.0, -86.0, 6.0),
            17.0,
            10.0,
        ),
        10.0,
    );
    // Its rim beside the open nose.
    d = join(
        d,
        limb(m, vec3(-24.0, 30.0, 34.0), vec3(40.0, 14.0, 32.0), 9.0, 9.0),
        10.0,
    );
    d = join(
        d,
        limb(m, vec3(40.0, 14.0, 32.0), vec3(98.0, -34.0, 15.0), 9.0, 9.0),
        8.0,
    );
    d = cut(
        d,
        egg(q - vec3(28.0, 14.0, 0.0), vec3(64.0, 34.0, 25.0)),
        7.0,
    );
    // The shelf over the eye.
    d = join(
        d,
        limb(m, vec3(-48.0, 32.0, 34.0), vec3(8.0, 28.0, 70.0), 9.0, 8.0),
        11.0,
    );
    // The cheek: from over the ear forward, deep and swollen, up behind the
    // eye and round under it.
    d = join(
        d,
        limb(
            m,
            vec3(-108.0, -14.0, 46.0),
            vec3(-72.0, -20.0, 82.0),
            16.0,
            15.0,
        ),
        9.0,
    );
    let swollen = limb(
        m * vec3(1.0, 0.72, 1.0),
        vec3(-72.0, -15.0, 84.0),
        vec3(-18.0, -30.0, 91.0),
        14.0,
        11.0,
    );
    d = join(d, swollen, 8.0);
    d = join(
        d,
        limb(
            m,
            vec3(-18.0, -44.0, 90.0),
            vec3(22.0, -44.0, 76.0),
            11.0,
            10.0,
        ),
        8.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(22.0, -44.0, 76.0),
            vec3(34.0, -38.0, 34.0),
            11.0,
            15.0,
        ),
        9.0,
    );
    d = join(
        d,
        limb(m, vec3(22.0, -40.0, 76.0), vec3(28.0, -4.0, 74.0), 7.0, 5.0),
        6.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(-30.0, -36.0, 91.0),
            vec3(-32.0, -4.0, 84.0),
            7.0,
            5.0,
        ),
        6.0,
    );
    // The dense bone of the ear, loose in its hollow.
    d = join(
        d,
        egg(m - vec3(-108.0, -46.0, 38.0), vec3(16.0, 12.0, 12.0)),
        3.0,
    );
    // Holes for the great nerves of the lips.
    d = cut(
        d,
        limb(
            m,
            vec3(30.0, -30.0, 52.0),
            vec3(70.0, -34.0, 46.0),
            8.0,
            7.0,
        ),
        4.0,
    );
    d + 0.7 * flow(q * 0.09).x + 0.35 * flow(q * 0.3).y
}

/// The lower jaw: deep, heavy, its front bent down like the snout.
fn jaw(q: Vec3) -> f32 {
    let m = both(q);
    let thin = |a: Vec3, b: Vec3, r: f32, s: f32| {
        let k = vec3(1.0, 1.0, 1.7);
        limb(m * k, a * k, b * k, r, s) * 0.75
    };
    let mut d = thin(
        vec3(-70.0, -44.0, 60.0),
        vec3(-66.0, -104.0, 56.0),
        20.0,
        30.0,
    );
    d = join(
        d,
        egg(m - vec3(-76.0, -34.0, 62.0), vec3(12.0, 9.0, 18.0)),
        8.0,
    );
    d = join(
        d,
        thin(
            vec3(-48.0, -70.0, 59.0),
            vec3(-26.0, -44.0, 60.0),
            17.0,
            9.0,
        ),
        10.0,
    );
    d = join(
        d,
        thin(
            vec3(-60.0, -106.0, 55.0),
            vec3(44.0, -112.0, 32.0),
            27.0,
            23.0,
        ),
        14.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(40.0, -112.0, 26.0),
            vec3(104.0, -124.0, 10.0),
            20.0,
            17.0,
        ),
        14.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(100.0, -122.0, 9.0),
            vec3(132.0, -132.0, 7.0),
            17.0,
            11.0,
        ),
        10.0,
    );
    d = cut(
        d,
        egg(m - vec3(66.0, -116.0, 39.0), vec3(11.0, 5.0, 8.0)),
        3.0,
    );
    d + 0.7 * flow(q * 0.09).x + 0.35 * flow(q * 0.3).y
}

impl Frame<'_> {
    /// Skull and lower jaw, each of one piece.
    fn skull(&mut self) {
        let swim = self.swim;
        let bones: [(fn(Vec3) -> f32, Vec3, Vec3); 2] = [
            (
                cranium,
                vec3(-176.0, -100.0, -112.0),
                vec3(182.0, 60.0, 112.0),
            ),
            (jaw, vec3(-100.0, -156.0, -92.0), vec3(156.0, -16.0, 92.0)),
        ];
        for (far, low, high) in bones {
            let skin = nets(low, high, 1.5, &far);
            for t in &skin.tris {
                let c = t.map(|i| {
                    let (p, n) = (skin.p[i], skin.n[i]);
                    let at = swim.at(unhead(p));
                    let n = (swim.at(unhead(p + n)) - at).normalize();
                    let old = 1.0 - 0.10 * noise(vec2(p.x * 0.05 + p.y * 0.03, p.z * 0.05)).abs();
                    let mut q = corner(at, n, IVORY * old);
                    q.uv = vec2(p.z * 0.02, p.x);
                    q
                });
                self.c.tris.push(Tri { c, kind: BONE });
            }
        }
    }

    fn w(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.swim.at(vec3(x, y, z) * 0.001) * 1000.0
    }

    /// A place in the head, by the millimetres of the head.
    fn h(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.swim.at(unhead(vec3(x, y, z))) * 1000.0
    }

    /// A stretch in the head: ahead, up and out.
    fn span(&self, half: Vec3) -> [Vec3; 3] {
        let o = unhead(Vec3::ZERO);
        [Vec3::X * half.x, Vec3::Y * half.y, Vec3::Z * half.z].map(|d| (unhead(d) - o) * 1000.0)
    }

    fn spine(&mut self) {
        let mut from = 122.0f32;
        for i in 0..50usize {
            let long = match i {
                0..6 => 4.6,
                6..23 => 14.0 + 0.50 * (i - 6) as f32,
                23..25 => 22.0,
                _ => 22.0 * (1.0 - 0.0235 * (i - 25) as f32),
            };
            let (a, b) = (from, from + long * 0.86);
            from += long;
            let m = (a + b) * 0.5;
            if b > 962.0 {
                break;
            }
            let r =
                8.5 * smooth(100.0, 230.0, m).max(0.75) * (1.0 - 0.80 * smooth(560.0, 960.0, m));
            let way = [a, m, b].map(|x| self.w(x, chord(x), 0.0));
            self.c.rod(BONE, IVORY, &way, |t| {
                r * (0.82 + 0.22 * (2.0 * t - 1.0).powi(2)) * (1.0 - (2.0 * t - 1.0).powi(40))
            });
            let left = smooth(900.0, 640.0, m);
            // The blade over it is low, the arms broad.
            let up = 15.0 * left * smooth(110.0, 200.0, m);
            if up > 1.0 {
                for k in [-0.16f32, 0.0, 0.16] {
                    let way = [
                        self.w(m + k * long, chord(m) + 0.7 * r, 0.0),
                        self.w(m + k * long + 0.2 * up, chord(m) + r + 0.6 * up, 0.0),
                        self.w(m + 1.3 * k * long + 0.3 * up, chord(m) + r + up, 0.0),
                    ];
                    self.c
                        .rod(BONE, IVORY, &way, |t| 2.6 * (1.0 - t.powi(12)).max(0.02));
                }
            }
            for s in [1.0f32, -1.0] {
                let wide = if i < 6 {
                    6.0
                } else {
                    14.0 + 16.0 * smooth(470.0, 560.0, m)
                };
                let wide = wide * smooth(930.0, 640.0, m);
                if wide > 2.0 {
                    for k in [-0.12f32, 0.12] {
                        let way = [
                            self.w(m, chord(m), 0.6 * r * s),
                            self.w(m + k * long, chord(m) - 0.5, (r + 0.5 * wide) * s),
                            self.w(m + 1.4 * k * long, chord(m) - 2.0, (r + wide) * s),
                        ];
                        self.c.rod(BONE, IVORY, &way, |t| {
                            2.8 * (1.0 - t.powi(10)).max(0.02) * (long / 20.0).max(0.5)
                        });
                    }
                }
                // Bones that guard the vessels under the tail.
                if (25..42).contains(&i) {
                    let down = 17.0 * smooth(900.0, 600.0, m);
                    let way = [
                        self.w(b, chord(b) - 0.8 * r, 4.0 * s),
                        self.w(b + 1.0, chord(b) - r - 0.5 * down, 2.4 * s),
                        self.w(b + 3.0, chord(b) - r - down, 0.0),
                    ];
                    self.c.rod(BONE, IVORY, &way, |t| 1.9 + 0.5 * t);
                }
            }
        }
        let pads: Vec<Vec3> = (0..=40)
            .map(|i| 124.0 + 820.0 * i as f32 / 40.0)
            .map(|x| self.w(x, chord(x), 0.0))
            .collect();
        self.c.rod(SOFT, vec3(0.60, 0.58, 0.50), &pads, |t| {
            6.4 * (1.0 - 0.80 * smooth(0.45, 1.0, t))
        });
        for s in [1.0f32, -1.0] {
            let ends = [self.w(588.0, 4.0, 24.0 * s), self.w(612.0, -8.0, 29.0 * s)];
            self.c.bone(ends[0], ends[1], 2.6);
        }
        // The breastbone, one broad plate.
        let at = self.w(222.0, -74.0, 0.0);
        self.c.egg(
            BONE,
            IVORY,
            at,
            [vec3(24.0, -5.0, 0.0), Vec3::Y * 3.0, Vec3::Z * 13.0],
            0.08,
        );
    }

    fn ribs(&mut self, s: f32, open: bool) {
        for i in 0..17 {
            let k = i as f32;
            let x = 156.0 + 16.9 * k + 0.22 * k * k;
            let end = 0.22 + 0.010 * k + 0.12 * smooth(12.0, 16.0, k);
            let end = if open { 0.70 } else { end };
            let sweep = 14.0 + 3.2 * k;
            let mut way = vec![self.w(x, chord(x) - 1.0, 9.0 * s)];
            for j in 0..=8 {
                let a = 0.80 + (end - 0.80) * j as f32 / 8.0;
                let p = wall(x + sweep * (0.80 - a) / 0.60, a, 19.0);
                way.push(self.w(p.x, p.y, p.z * s));
            }
            // As thick as a wrist, and solid.
            let thick = 5.6 - 1.4 * smooth(11.0, 16.0, k);
            self.c.rod(BONE, IVORY, &way, |t| {
                thick
                    * (0.62 + 0.42 * (t * PI).sin().max(0.0).powf(0.6))
                    * (1.0 - t.powi(30)).max(0.02)
            });
            if !open && i < 16 {
                let line: Vec<Vec3> = (0..=8)
                    .map(|j| {
                        let a = 0.78 + (end + 0.02 - 0.78) * j as f32 / 8.0;
                        let p = wall(x + 9.0 + sweep * (0.80 - a) / 0.60, a, 20.0);
                        self.w(p.x, p.y, p.z * s)
                    })
                    .collect();
                self.c.meat(RED * 0.95, &line, 6.0);
            }
        }
    }

    /// Teeth, horn and eye of one side of the head.
    fn mouth(&mut self, s: f32) {
        let line = |f: &Self, way: &[(f32, f32, f32)]| -> Vec<Vec3> {
            way.iter().map(|&(x, y, z)| f.h(x, y, z * s)).collect()
        };
        // Seven teeth to a row, each with two ridges, worn from the front.
        for k in 0..7 {
            let x = -34.0 + 14.0 * k as f32;
            for (y, up) in [(-66.0, 1.0f32), (-82.0, -1.0)] {
                let at = self.h(x, y + up * 3.0, 29.0 * s);
                let half = self.span(vec3(6.4, 8.0, 8.0));
                self.c.egg(BONE, vec3(0.58, 0.52, 0.40), at, half, 0.0);
                for o in [-2.8f32, 2.8] {
                    let ridge = line(
                        self,
                        &[
                            (x + o, y - up * 4.2, 22.5),
                            (x + o, y - up * 5.0, 29.0),
                            (x + o, y - up * 4.2, 35.5),
                        ],
                    );
                    self.c.rod(BONE, vec3(0.66, 0.61, 0.50), &ridge, |_| 0.75);
                }
            }
        }
        // Horny plates in front, that crush the weed.
        for (at, half) in [
            (vec3(112.0, -84.0, 7.0), vec3(34.0, 5.0, 11.0)),
            (vec3(112.0, -106.0, 7.0), vec3(32.0, 6.0, 11.0)),
        ] {
            let (at, half) = (self.h(at.x, at.y, at.z * s), self.span(half));
            self.c.egg(SOFT, vec3(0.42, 0.30, 0.22), at, half, 0.12);
        }
        // Its eye, small, in a cup of muscle.
        let e = SIGHT.at;
        let (at, half) = (
            self.h(e.x, e.y, (e.z - 1.0) * s),
            self.span(Vec3::splat(SIGHT.ball * 0.97)),
        );
        self.c.egg(SOFT, vec3(0.70, 0.68, 0.62), at, half, 0.0);
        for k in 0..6 {
            let (y, x) = (k as f32 / 6.0 * TAU).sin_cos();
            let way = line(
                self,
                &[
                    (-26.0, -4.0, 52.0),
                    (e.x + 9.0 * x - 5.0, e.y + 9.0 * y, 84.0),
                    (e.x + 8.0 * x, e.y + 8.0 * y, e.z - 2.0),
                ],
            );
            self.c.meat(RED * 1.2, &way, 1.5);
        }
    }

    fn muscles(&mut self, s: f32, open: bool) {
        let swim = self.swim;
        let put = move |p: Vec3| swim.at(p * 0.001) * 1000.0;
        let c = &mut self.c;
        let mut lay = |from: f32,
                       to: f32,
                       low: &dyn Fn(f32) -> f32,
                       top: &dyn Fn(f32) -> f32,
                       (deep, belly): (f32, f32),
                       (lean, cords): (f32, f32),
                       tone: f32,
                       ends: (f32, f32)| {
            let colour = RED * 1.25 * tone;
            let b = Band {
                from,
                to,
                low,
                top,
                deep,
                belly,
                lean,
                cords,
                colour,
                ends,
            };
            laid(c, s, &b, &wall, &put);
        };
        let split = |_: f32| 0.83;
        let ridge = |x: f32| 0.655 - 0.10 * smooth(560.0, 760.0, x);
        let under = |x: f32| 0.30 - 0.29 * smooth(500.0, 600.0, x);
        let from = if open { TAIL } else { 98.0 };
        // What lifts the tail, in two strands along the back.
        lay(
            from,
            872.0,
            &split,
            &|_| 0.997,
            (9.0, 3.6),
            (0.08, 6.0),
            1.10,
            (0.02, 0.16),
        );
        lay(
            from,
            868.0,
            &ridge,
            &|x| split(x) + 0.003,
            (9.0, 4.2),
            (-0.10, 6.0),
            1.0,
            (0.02, 0.15),
        );
        // And what pulls it down.
        let from = if open { TAIL } else { 462.0 };
        lay(
            from,
            870.0,
            &under,
            &|x| ridge(x) + 0.004,
            (9.0, 4.0),
            (0.14, 10.0),
            1.06,
            (0.0, 0.18),
        );
        if open {
            let rim = |u: f32, v: f32| {
                let mid = vec3(TAIL, chord(TAIL), 0.0);
                let q = mid + (wall(TAIL, u, 9.0) - mid) * v;
                put(vec3(q.x, q.y, q.z * s)) * 0.001
            };
            let n = (put(vec3(TAIL - 1.0, 0.0, 0.0)) - put(vec3(TAIL, 0.0, 0.0))).normalize();
            sheet(c.tris, MEAT, 120, 60, |u, v| {
                let ring = (v * 9.0 + 0.8 * noise(vec2(u * 9.0, v * 5.0))).fract();
                let seam = (2.0 * ring - 1.0).abs().powi(8);
                let mut q = corner(rim(u, v), n, (RED * 1.2).lerp(SINEW, 0.30 * seam));
                q.uv = vec2(v * 2.0 + u, u * 90.0);
                q
            });
            return;
        }
        // The straight one of the belly, and the great sheet that wraps the
        // flank from the armpit to the root of the tail.
        lay(
            196.0,
            560.0,
            &|_| 0.004,
            &|x| (under(x) + 0.004).min(0.20),
            (11.0, 2.6),
            (0.0, 5.0),
            0.98,
            (0.05, 0.12),
        );
        lay(
            236.0,
            600.0,
            &|x| 0.205 + 0.09 * smooth(500.0, 600.0, x),
            &|x| ridge(x) + 0.004,
            (9.5, 2.6),
            (0.9, 17.0),
            0.92,
            (0.10, 0.16),
        );
        // Neck and throat, thick as the head.
        lay(
            100.0,
            206.0,
            &|_| 0.42,
            &|x| ridge(x) + 0.004,
            (9.5, 3.4),
            (-0.6, 6.0),
            1.05,
            (0.06, 0.10),
        );
        lay(
            100.0,
            200.0,
            &|_| 0.004,
            &|_| 0.425,
            (9.5, 3.2),
            (0.4, 9.0),
            1.0,
            (0.06, 0.10),
        );
    }

    /// Muzzle and paddle flayed: the flesh just under the hide, which there is
    /// one felt of muscle, and at the tail a sheet of sinew.
    fn hide_of_meat(&mut self, deep: bool) {
        let swim = self.swim;
        let shrunk = |by: f32| move |p: Vec3| far(p) + by / 1000.0;
        let face = shrunk(3.6);
        // The paddle's flesh comes out from under the great muscles.
        let tail = |p: Vec3| far(p) + (2.6 + 21.0 * smooth(0.875, 0.805, p.x)) / 1000.0;
        let mut lay = |low: Vec3,
                       high: Vec3,
                       cell: f32,
                       d: &(dyn Fn(Vec3) -> f32 + Sync),
                       on: &dyn Fn(Vec3) -> bool,
                       dye: &dyn Fn(Vec3) -> (Vec3, f32, f32)| {
            let skin = nets(low, high, cell, d);
            for t in &skin.tris {
                if !t.iter().all(|&i| on(skin.p[i])) {
                    continue;
                }
                let c = t.map(|i| {
                    let (p, n) = (skin.p[i], skin.n[i]);
                    let (colour, u, v) = dye(p);
                    let at = swim.at(p);
                    let mut q = corner(at, (swim.at(p + n * 0.002) - at).normalize(), colour);
                    q.uv = vec2(u, v);
                    q
                });
                self.c.tris.push(Tri { c, kind: MEAT });
            }
        };
        let eye = SIGHT.at;
        lay(
            vec3(-0.02, -0.085, -0.060),
            vec3(0.112, 0.075, 0.060),
            0.0012,
            &face,
            &|p| {
                let q = head(p);
                let e = (q.truncate() - eye.truncate()).length();
                p.x < 0.108 && e > 15.0 && !(deep && p.z > 0.0)
            },
            &|p| {
                // Strands run from brow and cheek down into the lips.
                let q = head(p);
                let run = vec2(q.x, q.y).rotate(vec2(0.62, 0.78));
                let u = run.y * 0.10 + 0.5 * noise(vec2(q.x, q.y) * 0.03) + q.z * 0.03;
                let seam = (2.0 * u.rem_euclid(1.0) - 1.0).abs().powi(8);
                let lip = smooth(-70.0, -118.0, q.y) * smooth(40.0, 90.0, q.x);
                let nose = smooth(150.0, 196.0, q.x) * smooth(10.0, 50.0, q.y);
                let e = (q.truncate() - eye.truncate()).length();
                let colour = (RED * 1.35)
                    .lerp(vec3(0.46, 0.20, 0.16), 0.30 * seam + 0.35 * lip)
                    .lerp(SINEW, 0.7 * nose + 0.45 * smooth(26.0, 18.0, e));
                (colour, u, run.x)
            },
        );
        lay(
            vec3(0.785, -0.04, -0.135),
            vec3(1.005, 0.045, 0.135),
            0.0014,
            &tail,
            &|p| p.x > 0.800,
            &|p| {
                // Sinews spread like the ribs of a fan.
                let d = vec2(p.x - 0.70, p.z);
                let u = d.y.atan2(d.x) * 26.0 + 0.4 * noise(vec2(p.x, p.z) * 20.0);
                let seam = (2.0 * u.rem_euclid(1.0) - 1.0).abs().powi(6);
                let fan = smooth(0.83, 0.95, p.x).max(smooth(0.035, 0.070, p.z.abs()));
                let colour = (RED * 1.25)
                    .lerp(vec3(0.33, 0.215, 0.165), 0.80 * fan)
                    .lerp(SINEW * 0.8, (0.45 * seam * fan).min(0.8));
                (colour, u, d.length() * 1000.0)
            },
        );
    }

    fn flipper(&mut self, s: f32, open: bool) {
        let (oar, swim) = (arm(s), self.swim);
        let long = ARM * 1000.0;
        let e = |x: f32, y: f32, z: f32| swim.at(oar.place(vec3(x * long, y, z) * 0.001)) * 1000.0;
        // The shoulder blade, against the first ribs.
        let blade = |u: f32, v: f32| {
            let p = wall(196.0 + 46.0 * u, 0.44 + 0.27 * v, 14.0);
            let v = v * (1.0 - 0.16 * (2.0 * u - 1.0).powi(2));
            let p = vec3(
                p.x,
                wall(p.x, 0.44 + 0.27 * v, 14.0).y,
                wall(p.x, 0.44 + 0.27 * v, 14.0).z,
            );
            let fan = 0.22 + 0.78 * (v * PI * 0.5).sin().powf(1.15);
            swim.at(vec3(219.0 + (p.x - 219.0) * fan, p.y, p.z * s) * 0.001)
        };
        sheet(self.c.tris, BONE, 50, 40, |u, v| {
            let n = bent(blade, u.clamp(0.01, 0.99), v.clamp(0.01, 0.99));
            corner(blade(u, v), if n.z * s < 0.0 { -n } else { n }, IVORY)
        });
        // Its ridge.
        let ridge: Vec<Vec3> = [0.47f32, 0.54, 0.60, 0.66]
            .map(|a| wall(216.0 - 14.0 * (a - 0.47), a, 11.0))
            .map(|p| self.w(p.x, p.y, p.z * s))
            .to_vec();
        self.c.rod(BONE, IVORY, &ridge, |t| 3.4 - 2.2 * t);
        let p = wall(221.0, 0.43, 16.0);
        let (socket, elbow, wrist) = (
            self.w(p.x, p.y, p.z * s),
            e(0.24, 0.0, 0.0),
            e(0.50, 0.0, 0.0),
        );
        self.c.bone(socket, elbow, 7.4);
        for y in [-7.0f32, 7.0] {
            self.c.bone(
                elbow.lerp(e(0.26, y, 0.0), 0.9),
                wrist.lerp(e(0.50, y, 0.0), 0.9),
                4.2,
            );
        }
        for k in 0..6 {
            let at = e(
                0.525 + 0.035 * (k / 3) as f32,
                -8.0 + 8.0 * (k % 3) as f32,
                0.0,
            );
            self.c.egg(BONE, IVORY, at, axes(3.4, 3.4, 3.2), 0.1);
        }
        for f in 0..5 {
            let y = -13.0 + 6.5 * f as f32;
            let end = [0.76f32, 0.88, 0.955, 0.965, 0.90][f];
            let parts = if f == 0 { 2 } else { 4 };
            for k in 0..parts {
                let at = |t: f32| {
                    let t = t / parts as f32;
                    e(0.60 + (end - 0.60) * t, y * (0.85 + 0.55 * t), 0.0)
                };
                self.c.bone(
                    at(k as f32 + 0.04),
                    at(k as f32 + 0.94),
                    2.9 - 0.45 * k as f32,
                );
            }
            if (1..4).contains(&f) {
                // Its nail.
                let at = e(end + 0.012, y * 1.38, 3.0);
                self.c
                    .egg(SOFT, vec3(0.40, 0.33, 0.26), at, axes(3.2, 3.2, 2.0), 0.0);
            }
        }
        if open {
            return;
        }
        // From shoulder and breast to the arm, and down to the fingers.
        for (x, a, thick) in [
            (188.0f32, 0.66f32, 9.0f32),
            (214.0, 0.70, 10.0),
            (246.0, 0.66, 10.0),
            (268.0, 0.54, 8.0),
            (196.0, 0.14, 9.0),
            (230.0, 0.10, 10.0),
            (262.0, 0.18, 9.0),
        ] {
            let p = wall(x, a, 9.0);
            let way = [
                self.w(p.x, p.y, p.z * s),
                socket.lerp(self.w(p.x, p.y, (p.z + 7.0) * s), 0.35),
                e(0.24, 0.0, 0.0),
            ];
            self.c.meat(RED * 1.3, &way, thick);
        }
        for k in 0..5 {
            let y = -13.0 + 6.5 * k as f32;
            for z in [-1.0f32, 1.0] {
                let way = [
                    e(0.16, y * 0.7, 7.0 * z),
                    e(0.36, y * 1.05, 9.5 * z),
                    e(0.56, y * 1.05, 5.0 * z),
                ];
                self.c.meat(RED * 1.25, &way, 6.2);
                let cord = [
                    e(0.50, y, 6.0 * z),
                    e(0.66, y * 1.1, 4.0 * z),
                    e(0.86, y * 1.3, 2.4 * z),
                ];
                self.c.rod(SOFT, SINEW, &cord, |t| 1.9 - 1.1 * t);
            }
        }
    }

    fn organs(&mut self) {
        let gut = vec3(0.60, 0.31, 0.24);
        let pink = vec3(0.66, 0.30, 0.29);
        let line = |f: &Self, way: &[(f32, f32, f32)]| -> Vec<Vec3> {
            way.iter().map(|&(x, y, z)| f.w(x, y, z)).collect()
        };
        // Lungs: two long flat sacks, side by side under the spine.
        for s in [1.0f32, -1.0] {
            let way: Vec<Vec3> = (0..=8)
                .map(|i| 192.0 + 48.0 * i as f32)
                .map(|x| self.w(x, chord(x) - 21.0, 33.0 * s))
                .collect();
            let bow = Bow::new(&way);
            let place = |u: f32, v: f32| {
                let (sin, cos) = (u * TAU).sin_cos();
                let size = (1.0 - (2.0 * v - 1.0).abs().powf(4.0)).max(0.0).sqrt();
                let lump = 1.0 + 0.05 * noise(vec2(u * 6.0, v * 26.0));
                (bow.at(v) + vec3(0.0, 12.5 * sin, 27.0 * cos) * size * lump) * 0.001
            };
            sheet(self.c.tris, SOFT, 60, 200, |u, v| {
                let n = bent(place, u, v.clamp(0.004, 0.996));
                let out = place(u, v) - bow.at(v) * 0.001;
                corner(place(u, v), if n.dot(out) < 0.0 { -n } else { n }, pink)
            });
            // Under each its own midriff, level like a shelf.
            let shelf = |u: f32, v: f32| {
                let x = 196.0 + 376.0 * v;
                let p = wall(x, 0.60, 21.0);
                swim_at(
                    self.swim,
                    vec3(
                        x,
                        chord(x) - 36.0 - 5.0 * (u * PI).sin() - 10.0 * u,
                        (3.0 + (p.z - 3.0) * u) * s,
                    ),
                )
            };
            sheet(self.c.tris, MEAT, 50, 160, |u, v| {
                let n = bent(shelf, u.clamp(0.01, 0.99), v.clamp(0.01, 0.99));
                let pale = smooth(0.42, 0.18, (u - 0.42).abs()) * smooth(0.02, 0.10, v);
                let mut q = corner(shelf(u, v), n, (RED * 1.25).lerp(SINEW, 0.5 * pale));
                q.uv = vec2(v * 30.0, u * 80.0);
                q
            });
        }
        // Windpipe, short, and the gullet beside it.
        let way = line(
            self,
            &[
                (120.0, -28.0, 3.0),
                (150.0, -26.0, 4.0),
                (178.0, -12.0, 5.0),
                (200.0, 6.0, 12.0),
            ],
        );
        self.c.rod(SOFT, vec3(0.66, 0.60, 0.50), &way, |t| {
            6.2 + 0.7 * (t * 110.0).sin()
        });
        let way = line(
            self,
            &[
                (118.0, -34.0, -4.0),
                (190.0, -24.0, -4.0),
                (260.0, -16.0, 0.0),
                (318.0, -22.0, 8.0),
            ],
        );
        self.c.rod(SOFT, gut * 0.92, &way, |_| 4.6);
        // The heart: broad, with two tips.
        let heart = self.w(212.0, -44.0, 6.0);
        for (at, half, colour) in [
            (
                vec3(0.0, 0.0, 0.0),
                [vec3(15.0, 4.0, 0.0), vec3(-3.0, 15.0, 0.0), Vec3::Z * 21.0],
                vec3(0.36, 0.030, 0.026),
            ),
            (
                vec3(3.0, -10.0, 11.0),
                [vec3(9.0, 0.0, 0.0), Vec3::Y * 13.0, Vec3::Z * 9.0],
                vec3(0.35, 0.030, 0.026),
            ),
            (
                vec3(3.0, -10.0, -10.0),
                [vec3(9.0, 0.0, 0.0), Vec3::Y * 12.0, Vec3::Z * 9.0],
                vec3(0.33, 0.028, 0.028),
            ),
            (
                vec3(-7.0, 13.0, 10.0),
                axes(9.0, 6.0, 9.0),
                vec3(0.28, 0.026, 0.032),
            ),
            (
                vec3(7.0, 13.0, 11.0),
                axes(8.0, 6.0, 8.0),
                vec3(0.25, 0.028, 0.038),
            ),
        ] {
            self.c.egg(SOFT, colour, heart + at, half, 0.07);
        }
        for k in 0..4 {
            let z = 8.0 + 4.5 * k as f32;
            let way = [
                heart + vec3(-12.0, 7.0 - k as f32, z),
                heart + vec3(-12.0, -4.0, z + 3.0),
                heart + vec3(-6.0, -17.0, z + 1.0),
            ];
            self.c
                .rod(SOFT, if k % 2 == 0 { ARTERY } else { VEIN }, &way, |t| {
                    1.1 - 0.7 * t
                });
        }
        // Liver, pushed up against the midriff, and its gall.
        for (x, y, z, half) in [
            (
                276.0,
                -30.0,
                30.0,
                [vec3(30.0, -7.0, 0.0), vec3(5.0, 25.0, 0.0), Vec3::Z * 32.0],
            ),
            (
                272.0,
                -32.0,
                -28.0,
                [vec3(32.0, -7.0, 0.0), vec3(5.0, 27.0, 0.0), Vec3::Z * 34.0],
            ),
        ] {
            let at = self.w(x, y, z);
            self.c.egg(SOFT, vec3(0.225, 0.045, 0.030), at, half, 0.09);
        }
        let at = self.w(296.0, -55.0, 24.0);
        self.c
            .egg(SOFT, vec3(0.13, 0.20, 0.07), at, axes(10.0, 6.0, 6.0), 0.03);
        // The stomach, with a gland as large as a fist upon it, then the two
        // horns where the gut begins.
        let at = self.w(334.0, -34.0, 34.0);
        self.c.egg(
            SOFT,
            gut * 1.08,
            at,
            [vec3(27.0, -6.0, 0.0), vec3(5.0, 24.0, 0.0), Vec3::Z * 32.0],
            0.05,
        );
        let at = self.w(318.0, -14.0, 60.0);
        self.c
            .egg(SOFT, vec3(0.62, 0.23, 0.18), at, axes(9.0, 8.0, 8.0), 0.05);
        for way in [
            &[
                (356.0, -46.0, 48.0),
                (372.0, -58.0, 52.0),
                (388.0, -52.0, 50.0),
            ][..],
            &[
                (372.0, -56.0, 52.0),
                (366.0, -72.0, 44.0),
                (354.0, -78.0, 34.0),
            ],
            &[
                (374.0, -56.0, 54.0),
                (376.0, -38.0, 62.0),
                (366.0, -26.0, 64.0),
            ],
        ] {
            let way = line(self, way);
            self.c.rod(SOFT, gut * 0.95, &way, |t| {
                7.0 * (1.0 - t.powi(6)).max(0.05).sqrt()
            });
        }
        // Forty metres of gut: the small one before, the wide one behind.
        for (layer, (from, to, turns, r, colour)) in [
            (388.0f32, 486.0f32, 8usize, 5.6f32, gut),
            (392.0, 490.0, 8, 5.6, gut * 1.05),
            (388.0, 486.0, 8, 5.6, gut * 0.95),
            (494.0, 636.0, 7, 9.6, vec3(0.50, 0.30, 0.20)),
            (500.0, 630.0, 7, 9.6, vec3(0.47, 0.27, 0.19)),
        ]
        .into_iter()
        .enumerate()
        {
            let l = (layer % 3) as f32;
            let mut way = Vec::new();
            for i in 0..=turns {
                let t = i as f32 / turns as f32;
                let x = from + (to - from) * t;
                let floor = wall(x, 0.0, 24.0 + r).y;
                let roof = chord(x) - 52.0 + 8.0 * smooth(500.0, 620.0, x);
                let side = wall(x, 0.40, 27.0 + r).z * (1.0 - 0.52 * l);
                let sway = 7.0 * noise(vec2(i as f32 * 2.3 + 0.4, l * 5.0 + 0.7));
                let y = if i % 2 == 0 {
                    floor + 0.18 * (roof - floor)
                } else {
                    roof
                } + sway;
                let bulge = if i % 2 == 0 { 0.86 } else { 0.95 };
                way.push((x - 0.75 * r, y, side * bulge));
                way.push((x + 0.75 * r, y + 2.0, side * bulge + 1.0));
            }
            let bow = Bow::new(&line(self, &way));
            for part in 0..6 {
                let piece: Vec<Vec3> = (0..=28)
                    .map(|i| bow.at((part as f32 + i as f32 / 28.0) / 6.0))
                    .collect();
                self.c.rod(SOFT, colour, &piece, |t| {
                    r * (1.0 + 0.055 * (t * 46.0).sin())
                });
            }
        }
        // The blind gut where they meet, with its two horns.
        let at = self.w(492.0, -34.0, 62.0);
        self.c.egg(
            SOFT,
            vec3(0.52, 0.28, 0.19),
            at,
            axes(13.0, 13.0, 9.0),
            0.05,
        );
        for y in [-1.0f32, 1.0] {
            let way = line(
                self,
                &[
                    (490.0, -34.0 + 8.0 * y, 64.0),
                    (482.0, -34.0 + 20.0 * y, 68.0),
                    (472.0, -34.0 + 27.0 * y, 66.0),
                ],
            );
            self.c.rod(SOFT, vec3(0.54, 0.29, 0.20), &way, |t| {
                5.0 * (1.0 - t.powi(5)).max(0.05).sqrt()
            });
        }
        let way = line(
            self,
            &[
                (628.0, 0.0, 16.0),
                (660.0, -12.0, 8.0),
                (690.0, -26.0, 2.0),
                (714.0, -34.0, 0.0),
            ],
        );
        self.c.rod(SOFT, gut * 0.82, &way, |t| 7.0 - 2.4 * t);
        // Kidneys, flat on the midriff at its hind end, and the bladder.
        for s in [1.0f32, -1.0] {
            let at = self.w(592.0, chord(592.0) - 24.0, 24.0 * s);
            self.c.egg(
                SOFT,
                vec3(0.29, 0.040, 0.034),
                at,
                axes(25.0, 7.0, 13.0),
                0.10,
            );
            let way = line(
                self,
                &[
                    (606.0, chord(606.0) - 29.0, 18.0 * s),
                    (640.0, -20.0, 12.0 * s),
                    (662.0, -38.0, 6.0 * s),
                ],
            );
            self.c.rod(SOFT, vec3(0.66, 0.54, 0.40), &way, |_| 1.3);
        }
        let at = self.w(666.0, -40.0, 2.0);
        self.c
            .egg(SOFT, vec3(0.62, 0.40, 0.33), at, axes(13.0, 7.0, 9.0), 0.04);
        // The tongue, narrow, far back between the teeth.
        let (at, half) = (self.h(20.0, -80.0, 4.0), self.span(vec3(82.0, 13.0, 18.0)));
        self.c.egg(SOFT, vec3(0.56, 0.24, 0.22), at, half, 0.08);
    }

    fn vessels(&mut self) {
        let along = |f: &Self, dy: f32, from: f32, to: f32, z: f32| -> Vec<Vec3> {
            (0..=24)
                .map(|i| {
                    let x = from + (to - from) * i as f32 / 24.0;
                    let thin = 1.0 - 0.65 * smooth(640.0, 940.0, x);
                    f.w(x, chord(x) + dy * thin, z * thin)
                })
                .collect()
        };
        let way = [
            self.w(208.0, -30.0, 9.0),
            self.w(200.0, -14.0, 9.0),
            self.w(212.0, 2.0, 7.0),
            self.w(236.0, chord(236.0) - 13.0, 3.0),
        ];
        self.c.rod(SOFT, ARTERY, &way, |_| 4.4);
        let way = along(self, -13.0, 232.0, 940.0, 3.0);
        self.c.rod(SOFT, ARTERY, &way, |t| 3.9 * (1.0 - 0.78 * t));
        let way = along(self, -15.0, 300.0, 940.0, -4.0);
        self.c.rod(SOFT, VEIN, &way, |t| 4.3 * (1.0 - 0.78 * t));
        for s in [1.0f32, -1.0] {
            for (dy, colour, r) in [(0.0f32, ARTERY, 2.4f32), (-5.0, VEIN, 2.6)] {
                let way = [
                    self.w(204.0, -16.0 + dy, 9.0 * s),
                    self.w(160.0, -30.0 + dy, 16.0 * s),
                    self.w(118.0, -30.0 + dy, 24.0 * s),
                    self.h(-40.0, -60.0 + 2.0 * dy, 50.0 * s),
                    self.h(60.0, -56.0 + 2.0 * dy, 50.0 * s),
                    self.h(140.0, -66.0 + 2.0 * dy, 44.0 * s),
                ];
                self.c.rod(SOFT, colour, &way, |t| r * (1.0 - 0.7 * t));
                // In a flipper and in the tail each artery runs in a bundle of
                // veins that keeps the warmth in.
                let p = wall(226.0, 0.42, 20.0);
                for k in 0..4 {
                    let o = (k as f32 - 1.5) * 1.9 + 0.3 * dy;
                    let oar = arm(s);
                    let e = |x: f32, y: f32| {
                        self.swim.at(oar.place(vec3(x * ARM, y * 0.001, 0.002))) * 1000.0
                    };
                    let way = [
                        self.w(210.0, -18.0 + dy, 10.0 * s),
                        self.w(p.x + o, p.y + dy, p.z * s),
                        e(0.26, o),
                        e(0.55, 1.5 * o),
                        e(0.86, 4.2 * o),
                    ];
                    self.c
                        .rod(SOFT, colour, &way, |t| 0.5 * r * (1.0 - 0.65 * t));
                }
            }
            for i in 0..24 {
                let x = 176.0 + 21.0 * i as f32;
                for (o, colour) in [(0.0f32, ARTERY), (2.6, VEIN)] {
                    let far = wall(x + 9.0, 0.72, 20.0);
                    let way = [
                        self.w(x + o, chord(x) - 12.0, 3.0 * s),
                        self.w(x + 3.0 + o, chord(x) - 6.0, 15.0 * s),
                        self.w(far.x + o, far.y, far.z * s),
                    ];
                    self.c.rod(SOFT, colour, &way, |t| 1.2 - 0.7 * t);
                }
            }
        }
        for k in 0..9 {
            let x = 396.0 + 26.0 * k as f32;
            for (o, colour) in [(0.0f32, ARTERY), (2.6, VEIN)] {
                let side = wall(x, 0.42, 25.0).z;
                let way = [
                    self.w(380.0 + o, chord(380.0) - 14.0, 2.0),
                    self.w(x - 6.0 + o, chord(x) - 44.0, 0.6 * side),
                    self.w(x + o, chord(x) - 66.0, side),
                    self.w(x + 4.0 + o, chord(x) - 92.0, 0.98 * side),
                ];
                self.c.rod(SOFT, colour, &way, |t| 1.4 - 0.85 * t);
            }
        }
    }

    fn nerves(&mut self) {
        // The brain, small, and smooth but for one deep furrow on each side.
        let brain = vec3(0.68, 0.47, 0.41);
        for s in [1.0f32, -1.0] {
            for (at, half) in [
                (vec3(-78.0, 24.0, 20.0), vec3(38.0, 26.0, 20.0)),
                (vec3(-122.0, 10.0, 13.0), vec3(17.0, 17.0, 15.0)),
            ] {
                let (at, half) = (self.h(at.x, at.y + 16.0, at.z * s), self.span(half));
                self.c.egg(SOFT, brain, at, half, 0.02);
            }
            let way = [
                self.h(-70.0, 66.0, 26.0 * s),
                self.h(-76.0, 48.0, 41.0 * s),
                self.h(-66.0, 26.0, 38.0 * s),
            ];
            self.c.rod(SOFT, brain * 0.6, &way, |_| 0.7);
            // To the eye, thin; to lips and bristles, the thickest of all.
            let way = [
                self.h(-60.0, 20.0, 18.0 * s),
                self.h(-28.0, 2.0, 56.0 * s),
                self.h(-6.0, 0.0, 100.0 * s),
            ];
            self.c.rod(SOFT, NERVE, &way, |_| 0.7);
            for k in 0..9 {
                let k = k as f32 - 4.0;
                let way = [
                    self.h(-70.0, 8.0, 24.0 * s),
                    self.h(-10.0, -26.0 + 0.8 * k, 62.0 * s),
                    self.h(60.0, -38.0 + 3.0 * k, 66.0 * s),
                    self.h(130.0, -44.0 + 11.0 * k, 72.0 * s),
                    self.h(188.0 - 1.5 * k * k, -38.0 + 17.0 * k, 66.0 * s),
                ];
                self.c.rod(SOFT, NERVE, &way, |t| 1.5 - 0.9 * t);
            }
            let way = [
                self.h(-70.0, 4.0, 26.0 * s),
                self.h(-40.0, -70.0, 66.0 * s),
                self.h(30.0, -104.0, 56.0 * s),
                self.h(120.0, -128.0, 24.0 * s),
            ];
            self.c.rod(SOFT, NERVE, &way, |t| 1.7 - 0.9 * t);
            let way = [
                self.h(-120.0, -4.0, 20.0 * s),
                self.w(150.0, -18.0, 14.0 * s),
                self.w(204.0, -20.0, 24.0 * s),
                self.w(290.0, -10.0, 26.0 * s),
                self.w(350.0, -20.0, 40.0 * s),
            ];
            self.c.rod(SOFT, NERVE, &way, |t| 1.2 - 0.6 * t);
            let oar = arm(s);
            for k in 0..5 {
                let k = k as f32;
                let x = 134.0 + 6.0 * k;
                let e = |x: f32, y: f32| {
                    self.swim.at(oar.place(vec3(x * ARM, y * 0.001, -0.002))) * 1000.0
                };
                let way = [
                    self.w(x, chord(x), 5.0 * s),
                    self.w(190.0 + 3.0 * k, 4.0 - 3.0 * k, 44.0 * s),
                    e(0.10, 2.0 * k - 4.0),
                    e(0.45, 3.4 * k - 7.0),
                    e(0.86, 7.6 * k - 15.0),
                ];
                self.c.rod(SOFT, NERVE, &way, |t| 1.5 - 0.9 * t);
            }
            for i in 0..24 {
                let x = 170.0 + 21.0 * i as f32;
                let far = wall(x + 16.0, 0.70, 19.0);
                let way = [
                    self.w(x, chord(x) + 8.0, 1.0 * s),
                    self.w(x + 4.0, chord(x) + 2.0, 14.0 * s),
                    self.w(far.x, far.y, far.z * s),
                ];
                self.c.rod(SOFT, NERVE, &way, |t| 0.95 - 0.5 * t);
            }
        }
        let cord: Vec<Vec3> = (0..=30)
            .map(|i| 118.0 + 560.0 * i as f32 / 30.0)
            .map(|x| {
                self.w(
                    x,
                    chord(x) + 9.0 * (1.0 - 0.6 * smooth(480.0, 680.0, x)),
                    0.0,
                )
            })
            .collect();
        self.c.rod(SOFT, NERVE, &cord, |t| 2.4 * (1.0 - 0.7 * t));
    }
}

fn swim_at(swim: Swim, p: Vec3) -> Vec3 {
    swim.at(p * 0.001)
}
