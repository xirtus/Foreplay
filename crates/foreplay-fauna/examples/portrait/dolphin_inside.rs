//! Orca and bottlenose dolphin without their blubber: muscle, or with the
//! left side opened skeleton, organs, vessels and nerves.
//!
//! What toothed whales share: a skull pushed together like a telescope, with
//! a dish that holds the melon, one blowhole over hidden air sacs, hollow
//! lower jaws filled with the fat that carries sound to the ear, short stiff
//! necks, five fingers in the flipper, loose hip bones, a stomach of several
//! rooms, kidneys in hundreds of pieces, and nets of small arteries. Numbers
//! of bones, ribs and teeth are those the books give for each kind; places
//! follow what is known of them, not a dissection. Places are thousandths of
//! the length, or shares of the hull at that place.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi::noise;
use crate::hummingbird_inside::{BONE, Clay, MEAT, SOFT};
use crate::trace::Tri;
use crate::whale::Swim;
use crate::whale_inside::{Band, DEEP, IVORY, RED, SINEW, laid};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::dolphin::{Coat, Fin, PEGS, Plan};
use foreplay_fauna::garibaldi::along;
use std::f32::consts::{PI, TAU};

const FAT: Vec3 = vec3(0.60, 0.47, 0.20);
/// How far a sperm whale's jaw hangs open here, so that its teeth are seen.
const GAPE: f32 = 0.15;
const TOOTH: Vec3 = vec3(0.66, 0.60, 0.44);

/// Numbers of the kind.
struct Kind {
    /// Bones of chest, loin and tail; ribs are as many as the first.
    spine: [usize; 3],
    teeth: usize,
    tooth: (f32, f32),
    /// Where the skull ends.
    nape: f32,
    /// Half its brain.
    brain: Vec3,
}

type Map = &'static [[f32; 2]];

/// Places along the plan the bones are drawn on and where they are in a sperm
/// whale: the back of its skull, and the root of its tail.
const HEAD: Map = &[[0.0, 0.0], [166.0, 262.0], [672.0, 690.0], [1000.0, 1000.0]];
/// The same in an orca, whose head is short: its eyes, its nape, its arms.
const ORCA_HEAD: Map = &[
    [0.0, 0.0],
    [125.0, 84.0],
    [166.0, 120.0],
    [252.0, 206.0],
    [360.0, 345.0],
    [430.0, 430.0],
    [1000.0, 1000.0],
];

struct Frame<'a> {
    plan: &'a Plan,
    swim: Swim,
    kind: Kind,
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

pub fn build(tris: &mut Vec<Tri>, plan: &Plan, swim: Swim, deep: bool) {
    let kind = match plan.coat {
        Coat::Orca => Kind {
            spine: [12, 10, 23],
            teeth: 12,
            tooth: (7.0, 1.9),
            nape: 166.0,
            brain: vec3(13.0, 11.0, 15.0),
        },
        Coat::Sperm => Kind {
            spine: [11, 8, 24],
            teeth: 22,
            tooth: (8.0, 1.9),
            nape: 166.0,
            brain: vec3(9.0, 7.0, 10.0),
        },
        // The bones of its neck stay apart; nine worn pegs above, eight below.
        Coat::Beluga => Kind {
            spine: [11, 9, 23],
            teeth: 9,
            tooth: (4.6, 1.35),
            nape: 158.0,
            brain: vec3(15.0, 13.0, 18.0),
        },
        Coat::Dolphin => Kind {
            spine: [13, 17, 27],
            teeth: 23,
            tooth: (3.4, 0.80),
            nape: 184.0,
            brain: vec3(20.0, 17.0, 24.0),
        },
    };
    let f = Frame { plan, swim, kind };
    let mut c = Clay { tris, mm: 0.001 };
    f.spine(&mut c);
    if plan.coat == Coat::Sperm {
        f.nose(&mut c, deep);
    } else {
        f.melon(&mut c);
    }
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        f.ribs(&mut c, s, open);
        f.skull(&mut c, s, open);
        f.muscles(&mut c, s, open);
    }
    for &fin in plan.blades() {
        f.fin(&mut c, fin, deep);
    }
    if deep {
        f.organs(&mut c);
        f.vessels(&mut c);
        f.nerves(&mut c);
    }
}

impl Frame<'_> {
    fn w(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.swim.at(vec3(self.real(x), y, z) * 0.001) * 1000.0
    }

    /// Where along the body a place is that the plan of an orca has at `x`: a
    /// quarter of a sperm whale is head, and its chest begins behind that.
    fn real(&self, x: f32) -> f32 {
        self.map().map_or(x, |m| along(m, x))
    }

    fn map(&self) -> Option<Map> {
        match self.plan.coat {
            Coat::Sperm => Some(HEAD),
            Coat::Orca => Some(ORCA_HEAD),
            _ => None,
        }
    }

    /// The other way round.
    fn home(&self, x: f32) -> f32 {
        let Some(map) = self.map() else {
            return x;
        };
        let k = map.windows(2).find(|w| x <= w[1][1]);
        let [a, b] = k.map_or([map[1], map[2]], |w| [w[0], w[1]]);
        a[0] + (x - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
    }

    fn eye(&self) -> Vec3 {
        let p = self.plan.eyes()[0] * 1000.0;
        vec3(self.home(p.x), p.y, p.z)
    }

    fn arm(&self) -> Vec3 {
        let p = self.plan.arm * 1000.0;
        vec3(self.home(p.x), p.y, p.z)
    }

    fn hull(&self, x: f32, a: f32) -> Vec3 {
        self.plan.hull((self.real(x) * 0.001).clamp(0.0, 1.0), a)
    }

    /// Top, bottom and half the width there.
    fn section(&self, x: f32) -> [f32; 3] {
        let at = |a: f32| self.hull(x, a) * 1000.0;
        [at(1.0).y, at(0.0).y, at(0.5).z]
    }

    fn wall(&self, x: f32, a: f32, deep: f32) -> Vec3 {
        let p = self.hull(x, a) * 1000.0;
        let [top, low, wide] = self.section(x);
        let (mid, half) = ((top + low) * 0.5, (top - low) * 0.5);
        let in_y = (1.0 - deep / half).max(0.45);
        let in_z = (1.0 - deep / wide.max(0.5)).max(0.45);
        vec3(x, mid + (p.y - mid) * in_y, p.z * in_z)
    }

    /// A place in the body: `h` from the belly -1 to the back 1, `r` out from
    /// the middle.
    fn within(&self, x: f32, h: f32, r: f32) -> Vec3 {
        let [top, low, wide] = self.section(x);
        let half = (top - low) * 0.5 - 13.0;
        let z = (wide - 13.0).max(2.0) * (1.0 - h * h).max(0.05).sqrt();
        self.w(x, (top + low) * 0.5 + h * half, r * z)
    }

    fn on(&self, s: f32, x: f32, a: f32, deep: f32) -> Vec3 {
        let p = self.wall(x, a, deep);
        self.w(p.x, p.y, p.z * s)
    }

    /// Height of the spine.
    fn chord(&self, x: f32) -> f32 {
        let [top, low, _] = self.section(x);
        let share = 0.60 + 0.10 * smooth(180.0, 340.0, x) - 0.12 * smooth(740.0, 950.0, x);
        low + (top - low) * share
    }

    fn lip(&self, x: f32) -> f32 {
        let end = self.plan.lips[self.plan.lips.len() - 1][0];
        // Bone lies deeper under the thick palate of a sperm whale.
        // It does not rise with the front of the nose either.
        let (deep, from) = if self.plan.coat == Coat::Sperm {
            (12.0, 0.078)
        } else {
            (0.0, 0.0)
        };
        deep + along(self.plan.lips, (self.real(x) * 0.001).clamp(from, end)) * 1000.0
    }

    fn spine(&self, c: &mut Clay) {
        let [chest, loin, tail] = self.kind.spine;
        let start = self.kind.nape + 4.0;
        let ends = [start + 26.0, 455.0, 655.0, 985.0];
        let mut row = Vec::new();
        for (i, (count, shrink)) in [(7, 0.0f32), (chest, -0.3), (loin, -0.05), (tail, 0.80)]
            .into_iter()
            .enumerate()
        {
            let from = if i == 0 { start } else { ends[i - 1] };
            let size = |k: usize| 1.0 - shrink * k as f32 / count as f32;
            let sum: f32 = (0..count).map(size).sum();
            let mut x = from;
            for k in 0..count {
                let long = (ends[i] - from) * size(k) / sum;
                row.push((x, long, i));
                x += long;
            }
        }
        for (x, long, part) in row {
            let (a, b, m) = (x, x + long * 0.84, x + long * 0.42);
            let r = 8.4 * (0.80 + 0.20 * smooth(200.0, 420.0, m)) * smooth(1040.0, 660.0, m);
            c.rod(
                BONE,
                IVORY,
                &[
                    self.w(a, self.chord(a), 0.0),
                    self.w(m, self.chord(m), 0.0),
                    self.w(b, self.chord(b), 0.0),
                ],
                |t| r * (0.78 + 0.26 * (2.0 * t - 1.0).powi(2)) * (1.0 - (2.0 * t - 1.0).powi(40)),
            );
            let left = smooth(930.0, 690.0, m);
            let y = self.chord(m);
            if part > 0 && left > 0.03 {
                // The blade over it.
                let up = (self.section(m)[0] - y - r - 13.0).clamp(4.0, 40.0) * left;
                let up = up * smooth(start, 300.0, m).max(0.45);
                for k in -1..=1 {
                    let k = k as f32 * long * 0.18;
                    c.rod(
                        BONE,
                        IVORY,
                        &[
                            self.w(m + k * 0.8, y + r * 0.7, 0.0),
                            self.w(m + k + 0.04 * up, y + r + up * 0.45, 0.0),
                            self.w(m + k * 1.2 + 0.12 * up, y + r + up, 0.0),
                        ],
                        |t| 0.14 * long.min(18.0) * (1.0 - t.powi(12)).max(0.02) + 0.3,
                    );
                }
            }
            for s in [1.0f32, -1.0] {
                if (1..=3).contains(&part) && m < 850.0 {
                    let wide = (14.0 + 17.0 * smooth(400.0, 500.0, m)) * smooth(870.0, 640.0, m);
                    let wide = wide.min(self.section(m)[2] * 0.72 - r - 9.0).max(2.0);
                    for k in [-0.13f32, 0.13] {
                        c.rod(
                            BONE,
                            IVORY,
                            &[
                                self.w(m, y, r * 0.6 * s),
                                self.w(m + k * long * 0.8, y - 1.0, (r + wide * 0.5) * s),
                                self.w(m + k * long * 1.4, y - 2.5, (r + wide) * s),
                            ],
                            |t| 0.13 * long.min(18.0) * (1.0 - t.powi(10)).max(0.02) + 0.3,
                        );
                    }
                }
                if part == 3 && (670.0..920.0).contains(&m) {
                    // Bones that guard the vessels under the tail.
                    let down = 17.0 * smooth(940.0, 720.0, m);
                    c.rod(
                        BONE,
                        IVORY,
                        &[
                            self.w(b, self.chord(b) - r * 0.8, 3.4 * s),
                            self.w(b + 1.0, self.chord(b) - r - down * 0.45, 2.0 * s),
                            self.w(b + 2.0, self.chord(b) - r - down, 0.0),
                        ],
                        |t| 1.8 + 0.5 * t,
                    );
                }
            }
        }
        // Pads between them.
        let pads: Vec<Vec3> = (0..=40)
            .map(|i| {
                let x = start + 3.0 + (960.0 - start) * i as f32 / 40.0;
                self.w(x, self.chord(x), 0.0)
            })
            .collect();
        c.rod(SOFT, vec3(0.56, 0.54, 0.46), &pads, |t| {
            6.0 * (1.0 - 0.80 * smooth(0.55, 1.0, t))
        });
        for s in [1.0f32, -1.0] {
            c.bone(
                self.within(645.0, -0.62, 0.35 * s),
                self.within(676.0, -0.56, 0.42 * s),
                1.8,
            );
        }
        // The breastbone in its pieces.
        for (k, wide) in [15.0f32, 11.0, 9.0].into_iter().enumerate() {
            let x = 224.0 + 21.0 * k as f32;
            let y = self.wall(x, 0.0, 17.0).y;
            c.egg(BONE, IVORY, self.w(x, y, 0.0), axes(10.0, 2.6, wide), 0.08);
        }
    }

    fn ribs(&self, c: &mut Clay, s: f32, open: bool) {
        let count = self.kind.spine[0];
        let start = self.kind.nape + 32.0;
        let place = |k: f32| start + (452.0 - start) * (k + 0.2) / count as f32;
        for i in 0..count {
            let k = i as f32;
            let x = place(k);
            let last = k / (count - 1) as f32;
            let end = if open {
                0.62
            } else {
                0.21 + 0.16 * last * last
            };
            let sweep = 22.0 + 34.0 * last;
            let line = |x: f32, deep: f32, end: f32| -> Vec<Vec3> {
                (0..=8)
                    .map(|j| {
                        let t = j as f32 / 8.0;
                        let a = 0.80 + (end - 0.80) * t;
                        self.on(
                            s,
                            x + sweep * (0.80 - a) / 0.59,
                            a,
                            deep + 5.0 * (1.0 - t).powi(3),
                        )
                    })
                    .collect()
            };
            let mut way = vec![self.w(x, self.chord(x), 9.0 * s)];
            way.extend(line(x, 15.0, end));
            c.rod(BONE, IVORY, &way, |t| {
                (if i == 0 { 4.2 } else { 3.3 }) * (0.78 + 0.28 * t) * (1.0 - t.powi(30)).max(0.02)
            });
            if !open && i < 8 {
                // Ribs of bone, not gristle, run on to the breastbone.
                let y = self.wall(224.0, 0.0, 17.0).y;
                c.rod(
                    BONE,
                    IVORY * 0.96,
                    &[
                        way[9],
                        self.on(s, 236.0 + 9.0 * k + 10.0, 0.11, 16.0),
                        self.w(218.0 + 7.5 * k, y, 11.0 * s),
                    ],
                    |_| 2.5,
                );
            }
            if !open && i + 1 < count {
                let m = (x + place(k + 1.0)) * 0.5;
                c.meat(RED * 0.95, &line(m, 16.0, end + 0.02), 7.0);
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn skull(&self, c: &mut Clay, s: f32, open: bool) {
        let nape = self.kind.nape;
        let at = |x: f32, y: f32, z: f32| self.w(x, y, z * s);
        let eye = self.eye();
        let crown = self.section(nape * 0.86)[0] - 15.0;
        let floor = self.lip(nape * 0.6);
        // The beak of bone, broad and flat, that runs back into the dish.
        let root = nape * 0.64;
        let wide = |x: f32| self.hull(x, 0.52).z * 1000.0;
        // Under the great nose of a sperm whale it starts further back, and
        // is a long wedge.
        let sperm = self.plan.coat == Coat::Sperm;
        let tip = if sperm { self.home(50.0) } else { 5.0 };
        let beak = |u: f32, v: f32| {
            let x = tip + (root - tip) * u;
            let wedge = if sperm {
                0.40 + 0.60 * u.powf(0.8)
            } else {
                1.0
            };
            let (sa, ca) = (v * PI * 0.5).sin_cos();
            let up = if sperm { 7.0 } else { 4.0 } + 13.0 * smooth(0.35, 1.0, u);
            let up = up.min((self.section(x)[0] - self.lip(x) - 3.0) * 0.8);
            at(
                x,
                self.lip(x) + 2.0 + up * sa.max(0.0).powf(0.7),
                (wide(x) * 0.80 * wedge - 1.0).max(1.0) * ca.max(0.0).powf(0.8),
            ) * 0.001
        };
        sheet(c.tris, BONE, 200, 60, |u, v| {
            let n = bent(beak, u.clamp(0.003, 0.997), v.clamp(0.01, 0.99));
            let n = if n.y < 0.0 { -n } else { n };
            let mut q = corner(beak(u, v), n, IVORY);
            q.uv = vec2(v * 2.0, u * root);
            q
        });
        let plate = |c: &mut Clay, a: Vec3, b: Vec3, wide: f32, thick: f32| {
            let run = (b - a) * 0.5;
            let up = Vec3::X.cross(run).normalize() * thick;
            c.egg(BONE, IVORY, (a + b) * 0.5, [Vec3::X * wide, up, run], 0.05);
        };
        // The dish under the melon, up to the crest at the back, its rim
        // raised.
        let dish = |u: f32, v: f32| {
            let x = root * 0.80 + (nape * 0.90 - root * 0.80) * u;
            let up = floor + 6.0 + (crown - floor - 6.0) * u.powf(2.3);
            let rim = v * v * (1.0 - 0.55 * u);
            let half = wide(x.min(eye.x)) * (0.72 - 0.26 * u * u);
            let grain = 0.5 * noise(vec2(u * 9.0, v * 6.0));
            at(x, up + 7.0 * rim * u + grain, half * v) * 0.001
        };
        sheet(c.tris, BONE, 120, 70, |u, v| {
            let n = bent(dish, u.clamp(0.004, 0.996), v.clamp(0.01, 0.99));
            let n = if n.y < 0.0 { -n } else { n };
            let mut q = corner(dish(u, v), n, IVORY);
            q.uv = vec2(v * 2.0, u * 90.0);
            q
        });
        if sperm {
            // Outside, the dish stands on a wall of bone.
            let wall = |u: f32, v: f32| {
                let top = dish(u, 0.97) * 1000.0;
                let x = root * 0.80 + (nape * 0.90 - root * 0.80) * u;
                let foot = at(x, floor + 2.0 - 8.0 * u, wide(x.min(eye.x)) * 0.74);
                (top.lerp(foot, v) + self.swim.way(Vec3::Z * s) * 3.0 * (v * PI).sin()) * 0.001
            };
            sheet(c.tris, BONE, 90, 60, |u, v| {
                let n = bent(wall, u.clamp(0.004, 0.996), v.clamp(0.01, 0.99));
                let out = self.swim.way(Vec3::Z * s);
                let mut q = corner(wall(u, v), if n.dot(out) < 0.0 { -n } else { n }, IVORY);
                q.uv = vec2(v * 2.0, u * 60.0);
                q
            });
        }
        // Its rim, thick over the cheek.
        let rim: Vec<Vec3> = [0.02f32, 0.25, 0.5, 0.75, 0.98]
            .map(|u| dish(u, 0.97) * 1000.0 - Vec3::Y * 1.5)
            .to_vec();
        c.rod(BONE, IVORY, &rim, |t| 2.6 + 1.6 * (t * PI).sin());
        // The ledge over the eye, the temple with the joint of the jaw, and a
        // thin rod of cheek.
        plate(
            c,
            at(nape * 0.70, floor + 25.0, wide(root) * 0.35),
            at(eye.x + 2.0, eye.y + 7.5, eye.z - 4.0),
            0.11 * nape,
            4.0,
        );
        let joint = at(nape * 0.84, self.plan.look.y * 1000.0 - 6.0, eye.z - 1.0);
        plate(
            c,
            at(nape * 0.93, crown - 12.0, 8.0),
            joint,
            0.075 * nape,
            7.0,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                at(eye.x - 8.0, eye.y - 3.5, eye.z - 5.0),
                at(eye.x + 4.0, eye.y - 7.5, eye.z - 2.5),
                joint,
            ],
            |_| 1.2,
        );
        // The case of the brain; its left half is off when opened.
        let brain = self.kind.brain;
        let mid = vec3(nape * 0.86, crown - brain.y - 7.0, 0.0);
        let case = |u: f32, v: f32| {
            let (sa, ca) = (v * PI).sin_cos();
            let (su, cu) = (u * PI).sin_cos();
            let p = vec3(-(brain.x + 7.0) * cu, (brain.y + 6.0) * ca * su, 0.0);
            at(mid.x + p.x, mid.y + p.y, (brain.z + 6.0) * sa * su) * 0.001
        };
        if !open {
            sheet(c.tris, BONE, 90, 60, |u, v| {
                let n = bent(case, u.clamp(0.02, 0.98), v.clamp(0.01, 0.99));
                let out = case(u, v) - at(mid.x, mid.y, 0.0) * 0.001;
                corner(case(u, v), if n.dot(out) < 0.0 { -n } else { n }, IVORY)
            });
        }
        c.egg(
            BONE,
            IVORY,
            at(nape + 1.0, self.chord(nape + 4.0), 6.0),
            axes(4.5, 6.5, 5.5),
            0.0,
        );
        // The ear bone hangs free, as hard as stone.
        c.egg(
            BONE,
            IVORY * 1.12,
            at(nape * 0.87, mid.y - brain.y - 13.0, eye.z * 0.50),
            axes(5.5, 3.6, 3.6),
            0.12,
        );
        if sperm {
            self.long_jaw(c, s, joint);
        } else {
            self.jaw(c, s, mid.y - brain.y);
        }
        // Bone of the tongue.
        c.rod(
            BONE,
            IVORY,
            &[
                at(nape * 0.95, self.section(nape)[1] + 26.0, 0.0),
                at(nape * 0.96, self.section(nape)[1] + 27.0, 13.0),
                at(nape * 0.99, self.section(nape)[1] + 40.0, 24.0),
            ],
            |t| 3.6 - 1.4 * t,
        );
        // Eye with its muscles.
        let ball = self.plan.ball * 1000.0;
        c.egg(
            SOFT,
            vec3(0.62, 0.60, 0.55),
            at(eye.x, eye.y, eye.z - 0.5),
            axes(ball * 1.15, ball * 1.05, ball * 0.95),
            0.0,
        );
        c.egg(
            SOFT,
            Vec3::splat(0.006),
            at(eye.x, eye.y, eye.z + ball * 0.66),
            axes(ball * 0.62, ball * 0.50, ball * 0.26),
            0.0,
        );
        for k in 0..6 {
            let (sa, ca) = (k as f32 / 6.0 * TAU).sin_cos();
            c.meat(
                RED * 1.2,
                &[
                    at(eye.x + 12.0, eye.y + 5.0, eye.z * 0.45),
                    at(
                        eye.x + 5.0 + ball * ca,
                        eye.y + 2.0 + ball * sa,
                        eye.z * 0.78,
                    ),
                    at(
                        eye.x + ball * 0.8 * ca,
                        eye.y + ball * 0.8 * sa,
                        eye.z - 0.8,
                    ),
                ],
                1.9,
            );
        }
    }

    /// Lower jaw: thin in front, behind a tall hollow pan full of fat; and the
    /// teeth of both jaws.
    fn jaw(&self, c: &mut Clay, s: f32, ear: f32) {
        let nape = self.kind.nape;
        let at = |x: f32, y: f32, z: f32| self.w(x, y, z * s);
        let eye = self.eye();
        let floor = self.lip(nape * 0.6);
        let end = nape * 0.82;
        let jaw = |u: f32, v: f32| {
            let x = 6.0 + (end - 6.0) * u;
            let (sa, ca) = (v * TAU).sin_cos();
            let tall = 3.6 + 10.5 * smooth(0.48, 0.90, u) - 5.0 * smooth(0.93, 1.0, u);
            let round = (1.0 - (2.0 * u - 1.0).powi(20)).max(0.0).sqrt();
            let lip = self.lip(x);
            let y = lip - 3.4 - 0.62 * tall + 7.0 * smooth(0.85, 1.0, u);
            let z = (self.hull(x, 0.46).z * 1000.0 * 0.86 - 3.0).max(1.4);
            at(x, y + tall * ca * round, z + 2.3 * sa * round) * 0.001
        };
        sheet(c.tris, BONE, 200, 40, |u, v| {
            let n = bent(jaw, u.clamp(0.003, 0.997), v);
            let core = (jaw(u, 0.0) + jaw(u, 0.5)) * 0.5;
            let n = if n.dot(jaw(u, v) - core) < 0.0 { -n } else { n };
            let mut q = corner(jaw(u, v), n, IVORY);
            q.uv = vec2(v * 2.0, u * end);
            q
        });
        c.rod(
            SOFT,
            FAT,
            &[
                at(end * 0.62, floor - 8.0, eye.z * 0.62),
                at(end * 0.85, floor - 6.0, eye.z * 0.74),
                at(nape * 0.87, ear - 14.0, eye.z * 0.58),
            ],
            |t| 5.5 * (t * PI).sin().max(0.10).sqrt(),
        );
        // Teeth, all alike: pegs that fit between each other.
        let last = self.home(self.plan.lips[self.plan.lips.len() - 1][0] * 1000.0) - 6.0;
        let (long, thick) = self.kind.tooth;
        for i in 0..self.kind.teeth {
            for (half, up) in [(0.0f32, -1.0f32), (0.5, 1.0)] {
                let t = (i as f32 + 0.25 + half) / self.kind.teeth as f32;
                let x = 9.0 + (last - 9.0) * t;
                let z = (self.hull(x, 0.49).z * 1000.0 * 0.86 - 2.6).max(1.5);
                let y = self.lip(x) - up * 2.4;
                let size = 0.72 + 0.28 * (t * PI).sin();
                c.rod(
                    BONE,
                    TOOTH,
                    &[
                        at(x, y - up * long * 0.2, z),
                        at(x + 0.05 * long, y + up * long * 0.4, z + 0.3),
                        at(x + 0.16 * long, y + up * long * size, z - 0.05 * long),
                    ],
                    |t| thick * (1.0 - t.powf(2.2)).max(0.03).sqrt(),
                );
            }
        }
    }

    /// The lower jaw of a sperm whale: grown together for most of its length
    /// into one narrow bar, forked behind.
    fn long_jaw(&self, c: &mut Clay, s: f32, joint: Vec3) {
        let skin = |u: f32, v: f32| {
            let p = Plan::jaw(u, v, GAPE).0;
            vec3(p.x, p.y, p.z * s)
        };
        let bar = |u: f32, v: f32| {
            let u = 0.02 + 0.62 * u;
            let v = 0.5 * v;
            let mid = (skin(u, 0.0) + skin(u, 0.5)) * 0.5;
            let round = (1.0 - (2.0 * u / 0.66 - 1.0).powi(24)).max(0.0).sqrt();
            self.swim
                .at(mid.lerp(skin(u, v), 0.90 * round) - Vec3::Y * 0.0004)
        };
        sheet(c.tris, BONE, 200, 40, |u, v| {
            let n = bent(bar, u.clamp(0.003, 0.997), v.clamp(0.01, 0.99));
            let core = (bar(u, 0.0) + bar(u, 1.0)) * 0.5;
            let out = bar(u, v) - core + self.swim.way(Vec3::Z * s) * 1e-5;
            let mut q = corner(bar(u, v), if n.dot(out) < 0.0 { -n } else { n }, IVORY);
            q.uv = vec2(v * 2.0, u * 120.0);
            q
        });
        let to = |u: f32, r: f32| {
            let p = skin(u, 0.25);
            let mid = (skin(u, 0.0) + skin(u, 0.5)) * 0.5;
            self.swim.at(vec3(mid.x, mid.y, p.z * r)) * 1000.0
        };
        let fork = [to(0.56, 0.45), to(0.70, 0.62), to(0.86, 0.80), joint];
        c.rod(BONE, IVORY, &fork, |t| 3.4 + 4.2 * smooth(0.2, 0.8, t));
        c.rod(
            SOFT,
            FAT,
            &fork.map(|p| p - self.swim.way(Vec3::Z * s) * 5.0),
            |t| 3.2 * (t * PI).sin().max(0.08).sqrt(),
        );
        for i in 0..PEGS {
            let (a, b, thick) = Plan::peg(i, s, GAPE);
            let root = a - (b - a) * 0.8;
            c.rod(
                BONE,
                TOOTH,
                &[root, a, b].map(|p| self.swim.at(p) * 1000.0),
                |t| 1000.0 * thick * (1.0 - t.powf(3.0)).max(0.03).sqrt(),
            );
        }
    }

    /// The great nose of a sperm whale. Above lies the case, a barrel of oil;
    /// under it the junk, fat parted by walls of gristle; the left airway runs
    /// along the case to the blowhole, the right one flat between the two, from
    /// the lips in front that make its clicks to the sac on the skull.
    fn nose(&self, c: &mut Clay, open: bool) {
        let at = |x: f32, y: f32, z: f32| self.w(self.home(x), y, z);
        let palate = |x: f32| self.lip(self.home(x)) + 18.0;
        // How high the case and the junk meet.
        let seam = |x: f32| 22.0 - 8.0 * smooth(60.0, 200.0, x);
        let roof = |x: f32| self.section(self.home(x))[0] - 9.0;
        let half = |x: f32| self.section(self.home(x))[2];
        let oil = vec3(0.56, 0.45, 0.25);
        let case = |u: f32, v: f32| {
            let x = 24.0 + 196.0 * u;
            let (sa, ca) = (v * TAU).sin_cos();
            let ends = (1.0 - (2.0 * u - 1.0).abs().powi(5)).max(0.0).sqrt();
            let (top, low) = (roof(x), seam(x));
            let grain = 0.35 * noise(vec2(u * 30.0, (v * 40.0).sin()));
            at(
                x,
                (top + low) * 0.5 + (top - low) * 0.5 * ca * ends + grain,
                (half(x) * 0.66) * sa * ends,
            ) * 0.001
        };
        sheet(c.tris, SOFT, 160, 100, |u, v| {
            let n = bent(case, u.clamp(0.004, 0.996), v);
            let mid = (case(u, 0.0) + case(u, 0.5)) * 0.5;
            let n = if n.dot(case(u, v) - mid) < 0.0 { -n } else { n };
            // Its coat of gristle, woven slantwise.
            let weave = (u * 150.0 + v * 26.0)
                .sin()
                .max((u * 150.0 - v * 26.0).sin());
            let fibre = smooth(0.80, 1.0, weave);
            let patch = noise(vec2(u * 9.0, v * 7.0));
            corner(
                case(u, v),
                n,
                oil.lerp(SINEW, 0.08 + 0.30 * fibre + 0.12 * patch),
            )
        });
        // The junk: blocks of fat, each behind the last, with walls between.
        let blocks = 13;
        for i in 0..blocks {
            let t = (i as f32 + 0.5) / blocks as f32;
            let x = 24.0 + 172.0 * t;
            let (top, low) = (
                seam(x) - 3.0,
                palate(x) - 6.0 + 26.0 * (0.06 - t).max(0.0) * 9.0,
            );
            let deep = (top - low) * 0.5;
            let mid = low + deep;
            let wide = half(x) * (0.60 - 0.12 * t);
            let lean = vec3(-0.30 * deep, deep, 0.0);
            c.egg(
                SOFT,
                (FAT * 1.12).lerp(oil, 0.30 + 0.10 * noise(vec2(t * 40.0, 2.0))),
                at(x, mid, 0.0),
                [Vec3::X * 7.6, lean, Vec3::Z * wide],
                0.05,
            );
            c.egg(
                SOFT,
                SINEW * 0.92,
                at(x + 6.6, mid, 0.0),
                [Vec3::X * 1.4, lean * 1.05, Vec3::Z * wide * 1.03],
                0.03,
            );
        }
        // Lips that click, and the sac in front of them.
        for up in [1.0f32, -1.0] {
            c.egg(
                SOFT,
                vec3(0.050, 0.035, 0.036),
                at(19.0, 56.0 + 3.2 * up, -6.0),
                axes(4.2, 2.9, 15.0),
                0.05,
            );
        }
        let air = vec3(0.50, 0.24, 0.22);
        c.egg(
            SOFT,
            air,
            at(14.0, 40.0, 0.0),
            [vec3(2.2, 0.6, 0.0), vec3(-3.0, 17.0, 0.0), Vec3::Z * 22.0],
            0.08,
        );
        // The sac that lies on the crest of the skull like a mirror.
        c.egg(
            SOFT,
            air,
            at(224.0, 42.0, 0.0),
            [vec3(2.6, 0.0, 0.0), vec3(5.0, 27.0, 0.0), Vec3::Z * 38.0],
            0.06,
        );
        // Left airway, wide and round.
        let left: Vec<Vec3> = [
            (30.0, roof(30.0) + 6.0, 19.0),
            (46.0, roof(46.0) - 10.0, 0.62 * half(46.0)),
            (100.0, 40.0, 0.70 * half(100.0)),
            (165.0, 28.0, 0.66 * half(165.0)),
            (212.0, 2.0, 24.0),
            (238.0, -12.0, 8.0),
        ]
        .map(|(x, y, z)| at(x, y, z))
        .to_vec();
        c.rod(SOFT, air * 1.1, &left, |t| {
            4.6 + 1.2 * (t * PI).sin() + 0.25 * (t * 160.0).sin()
        });
        // Right airway, flat as a belt.
        for k in 0..5 {
            let z = -16.0 + 6.0 * k as f32;
            c.rod(
                SOFT,
                air,
                &[
                    at(21.0, 52.0, z),
                    at(60.0, seam(60.0) - 1.0, z),
                    at(150.0, seam(150.0) - 1.0, z),
                    at(222.0, 14.0, z * 0.8),
                ],
                |_| 3.4,
            );
        }
        if !open {
            // The muscle that draws the whole nose back: from the crest of the
            // skull forward over the case, each cord ending in a sinew.
            for s in [1.0f32, -1.0] {
                self.fan(
                    c,
                    s,
                    &|u| vec2(self.home(246.0 - 30.0 * u), 0.56 + 0.40 * u),
                    &|u| vec2(self.home(38.0 + 10.0 * u), 0.66 + 0.28 * u),
                    (4.5, 3.6, 11.0),
                    RED * 1.10,
                );
            }
        }
    }

    /// The lens of fat that sends its clicks forward, and the air sacs that
    /// make them.
    fn melon(&self, c: &mut Clay) {
        let nape = self.kind.nape;
        let blow = self.home(self.plan.blow * 1000.0);
        // It fills the whole round brow of a beluga.
        let brow = self.plan.coat == Coat::Beluga;
        let from = match self.plan.coat {
            Coat::Beluga => 14.0,
            _ if self.plan.crease > 0.0 => nape * 0.34,
            _ => nape * 0.085,
        };
        let to = blow - 7.0;
        let place = |u: f32, v: f32| {
            let x = from + (to - from) * u;
            // Across from one side over the top to the other.
            let r = 2.0 * v - 1.0;
            let a = 1.0 - 0.40 * r.abs();
            let ends = if brow { 7.0 } else { 13.0 } * (1.0 - (4.0 * u * (1.0 - u)).powf(0.45));
            let p = self.wall(x, a, 5.0 + 11.0 * r.abs().powi(4) + ends);
            // In front it runs down into the bone of the snout.
            let nose = smooth(if brow { 0.12 } else { 0.30 }, 0.0, u).powf(1.6);
            let y = p.y + (self.lip(x) + if brow { 13.0 } else { 5.0 } - p.y) * nose;
            self.w(p.x, y, p.z * r.signum() * (1.0 - 0.25 * nose)) * 0.001
        };
        sheet(c.tris, SOFT, 160, 120, |u, v| {
            let n = bent(place, u.clamp(0.004, 0.996), v.clamp(0.004, 0.996));
            let n = if n.y < 0.0 { -n } else { n };
            // Lobes of fat between strands of gristle.
            let q = vec2(u * 13.0, v * 11.0);
            let lobe = noise(q + 0.6 * noise(q * 1.7)).abs();
            let strand = smooth(0.16, 0.02, lobe);
            corner(place(u, v), n, (FAT * 1.05).lerp(SINEW, 0.35 * strand))
        });
        let blow = self.home(self.plan.blow * 1000.0);
        let floor = self.lip(nape * 0.5) + 15.0;
        let up = self.section(blow)[0];
        for (dy, dx, wide) in [
            (-7.0f32, -4.0f32, 13.0f32),
            (-14.0, 1.0, 10.0),
            (-20.0, -6.0, 8.0),
        ] {
            c.egg(
                SOFT,
                vec3(0.42, 0.17, 0.16),
                self.w(blow + dx, up + dy, 0.0),
                axes(5.0, 2.6, wide),
                0.12,
            );
        }
        c.rod(
            SOFT,
            vec3(0.50, 0.24, 0.22),
            &[
                self.w(blow, up - 3.0, 0.0),
                self.w(blow - 2.0, up - 20.0, 2.0),
                self.w(nape * 0.80, floor + 4.0, 3.0),
                self.w(nape * 0.92, self.lip(nape) - 12.0, 0.0),
            ],
            |t| 3.4 + 2.2 * t,
        );
    }

    /// A muscle spread between two lines on the wall, each `x` and share up the
    /// side; `(deep, belly, cords)`.
    fn fan(
        &self,
        c: &mut Clay,
        s: f32,
        from: &(dyn Fn(f32) -> Vec2 + Sync),
        to: &(dyn Fn(f32) -> Vec2 + Sync),
        (deep, belly, cords): (f32, f32, f32),
        colour: Vec3,
    ) {
        let place = |u: f32, v: f32| {
            let q = from(u).lerp(to(u), v);
            let edge = (4.0 * u * (1.0 - u)).max(0.0).powf(0.35);
            let ends = smooth(0.0, 0.16, v) * smooth(1.0, 0.72, v);
            let seam = (2.0 * (u * cords).fract() - 1.0).abs().powi(6);
            let out = belly * edge * (0.25 + 0.75 * ends) - 0.7 * seam;
            // Its edges run in under the skin of what lies beside it.
            let dive = 3.5 * (1.0 - edge) + 4.0 * smooth(0.05, 0.0, v);
            self.on(s, q.x, q.y, deep - out + dive) * 0.001
        };
        sheet(c.tris, MEAT, 220, 120, |u, v| {
            let n = bent(place, u.clamp(0.003, 0.997), v.clamp(0.006, 0.994));
            let n = if n.z * s < 0.0 { -n } else { n };
            let ragged = 0.03 * noise(vec2(u * cords * 2.0, cords));
            let sinew = smooth(0.10, 0.02, v + ragged).max(smooth(0.80, 0.97, v + ragged));
            let own = 1.0 + 0.10 * noise(vec2((u * cords).floor() * 3.1, cords));
            let seam = (2.0 * (u * cords).fract() - 1.0).abs().powi(10);
            let red = (colour * own).lerp(SINEW, 0.80 * sinew);
            let mut q = corner(
                place(u, v),
                n,
                red.lerp(vec3(0.46, 0.20, 0.16), 0.35 * seam),
            );
            q.uv = vec2(u * cords * 0.42, v * 90.0);
            q
        });
    }

    #[allow(clippy::too_many_lines)]
    fn muscles(&self, c: &mut Clay, s: f32, open: bool) {
        let wall = |x: f32, a: f32, deep: f32| self.wall(x, a, deep);
        let put = |p: Vec3| self.w(p.x, p.y, p.z);
        let nape = self.kind.nape;
        let tail = 672.0;
        let mut band = |from: f32,
                        to: f32,
                        low: &dyn Fn(f32) -> f32,
                        top: &dyn Fn(f32) -> f32,
                        (deep, belly): (f32, f32),
                        (lean, cords): (f32, f32),
                        colour: Vec3,
                        ends: (f32, f32)| {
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
        let flat = |v: f32| move |_: f32| v;
        let front = |own: f32| if open { tail } else { own };
        let split = |x: f32| 0.835 - 0.03 * smooth(300.0, 700.0, x);
        let ridge = |x: f32| 0.640 + 0.02 * smooth(500.0, 800.0, x);
        let under = |x: f32| 0.30 - 0.285 * smooth(500.0, 610.0, x);
        let first = |own: f32| if open { 0.0 } else { own };
        // Those that lift the tail.
        band(
            front(nape * 0.90),
            972.0,
            &split,
            &flat(0.997),
            (9.0, 4.2),
            (0.10, 4.0),
            RED * 1.18,
            (first(0.03), 0.34),
        );
        band(
            front(nape * 0.90),
            955.0,
            &ridge,
            &|x| split(x) + 0.002,
            (9.0, 5.0),
            (-0.12, 4.0),
            RED * 1.05,
            (first(0.03), 0.30),
        );
        // Those that pull it down.
        band(
            front(462.0),
            962.0,
            &under,
            &|x| ridge(x) + 0.004,
            (9.0, 4.6),
            (0.16, 7.0),
            RED * 1.12,
            (0.0, 0.30),
        );
        if open {
            band_cap(self, c, tail, s);
            return;
        }
        // Belly.
        band(
            262.0,
            640.0,
            &flat(0.004),
            &|x| (under(x) + 0.004).min(0.200),
            (10.0, 2.8),
            (0.0, 4.0),
            RED * 1.02,
            (0.04, 0.10),
        );
        band(
            262.0,
            560.0,
            &|x| 0.202 + 0.05 * smooth(490.0, 560.0, x),
            &|x| ridge(x) + 0.004,
            (10.5, 2.2),
            (2.0, 11.0),
            RED * 0.98,
            (0.0, 0.12),
        );
        // Throat and breast.
        let sperm = self.plan.coat == Coat::Sperm;
        band(
            nape * if sperm { 0.90 } else { 0.42 },
            292.0,
            &flat(0.004),
            &|x| 0.17 + 0.13 * smooth(nape * 0.45, nape * 1.05, x),
            (8.0, 2.6),
            (0.0, 6.0),
            RED * 1.08,
            (0.05, 0.05),
        );
        // Neck.
        band(
            nape * 0.86,
            302.0,
            &|x| 0.155 + 0.13 * smooth(nape * 0.45, nape * 1.05, x),
            &|x| ridge(x) + 0.006,
            (8.5, 3.6),
            (-0.5, 4.0),
            RED * 1.10,
            (0.07, 0.05),
        );
        let on = |x: f32, a: f32, deep: f32| self.on(s, x, a, deep);
        let arm = self.arm().x;
        // The shoulder blade, and what lies on it.
        let (a, b, d) = (
            on(arm - 22.0, 0.63, 15.0),
            on(arm + 72.0, 0.60, 15.0),
            on(arm + 14.0, 0.40, 15.0),
        );
        c.egg(
            BONE,
            IVORY,
            a.lerp(b, 0.5).lerp(d, 0.35),
            [(b - a) * 0.55, (a.lerp(b, 0.5) - d) * 0.62, Vec3::Z * 3.0],
            0.04,
        );
        self.fan(
            c,
            s,
            &|u| {
                vec2(
                    arm - 36.0 + 112.0 * u,
                    0.70 - 0.11 * (2.0 * u - 1.0).powi(2),
                )
            },
            &|u| vec2(arm - 3.0 + 26.0 * u, 0.375),
            (8.0, 6.0, 8.0),
            RED * 1.08,
        );
        self.fan(
            c,
            s,
            &|u| vec2(arm + 118.0 + 62.0 * u, 0.75 - 0.32 * u),
            &|u| vec2(arm + 27.0 - 2.0 * u, 0.40 - 0.05 * u),
            (8.0, 4.4, 9.0),
            RED * 0.98,
        );
        self.fan(
            c,
            s,
            &|u| vec2(arm - 26.0 + 128.0 * u, 0.02),
            &|u| vec2(arm - 5.0 + 30.0 * u, 0.345),
            (8.5, 5.6, 10.0),
            RED * 1.05,
        );
        // Temple, cheek, and the many small ones that shape the melon and
        // work the blowhole.
        let eye = self.eye();
        let fore = if self.plan.coat == Coat::Beluga {
            0.20
        } else {
            0.36
        };
        self.fan(
            c,
            s,
            &|u| vec2(nape * 0.80 + 34.0 * u, 0.90 - 0.20 * u),
            &|u| vec2(nape * 0.72 + 25.0 * u, 0.50),
            (8.0, 4.0, 6.0),
            RED * 1.12,
        );
        for k in 0..7 {
            let k = k as f32;
            c.meat(
                DEEP * 1.6,
                &[
                    self.w(eye.x - 9.0 + 2.6 * k, eye.y - 5.0, (eye.z - 2.0) * s),
                    self.w(eye.x - 12.0 + 3.0 * k, eye.y - 14.0, (eye.z - 1.0) * s),
                    self.w(eye.x - 20.0 + 4.6 * k, eye.y - 22.0, (eye.z - 6.0) * s),
                ],
                2.9,
            );
        }
        if !sperm {
            self.fan(
                c,
                s,
                &|u| vec2(nape * (fore + (0.86 - fore) * u), 0.585 + 0.03 * u),
                &|u| vec2(nape * (fore + 0.10 + (0.67 - fore) * u), 0.985),
                (6.5, 2.6, 13.0),
                RED * 1.14,
            );
            // Lip and cheek, along the jaws.
            let last = self.home(self.plan.lips[self.plan.lips.len() - 1][0] * 1000.0);
            for (low, high, cords) in [(0.505f32, 0.60f32, 5.0f32), (0.30, 0.485, 6.0)] {
                self.fan(
                    c,
                    s,
                    &|u| vec2(nape * 0.22, low + (high - low) * u),
                    &|u| vec2(last + 12.0, low + (high - low) * u),
                    (3.2, 1.6, cords),
                    DEEP * 1.9,
                );
            }
        }
        for k in 0..3 {
            let r = self.plan.ball * 1000.0 * (1.45 + 0.60 * k as f32);
            let ring: Vec<Vec3> = (0..=20)
                .map(|i| {
                    let (sa, ca) = (i as f32 / 20.0 * TAU).sin_cos();
                    let x = eye.x + r * ca;
                    let y = eye.y + 0.7 * r * sa;
                    let [top, low, wide] = self.section(x);
                    let h = ((2.0 * y - top - low) / (top - low)).clamp(-0.99, 0.99);
                    let z = wide * (1.0 - h * h).sqrt() - 2.8;
                    self.w(x, y, z * s)
                })
                .collect();
            c.rod(MEAT, RED * 1.25, &ring, |_| 1.3);
        }
    }

    /// Bones of the flippers; sinews that spread in the flukes.
    fn fin(&self, c: &mut Clay, fin: Fin, deep: bool) {
        let plan = self.plan;
        let on = |face: f32, u: f32, v: f32| self.swim.at(plan.fin(fin, face, u, v)) * 1000.0;
        let mid = |u: f32, v: f32| (on(1.0, u, v) + on(-1.0, u, v)) * 0.5;
        if let Fin::Flipper(side) = fin {
            let arm = self.arm();
            // Bones of a paddle are flat plates, narrow in the middle, that
            // together fill most of it. Each from one place to another in
            // the fin, half as wide as given at its ends.
            // They lie in a sole of gristle that has the shape of the paddle.
            for face in [1.0f32, -1.0] {
                let sole = |u: f32, v: f32| {
                    let (u, v) = (0.03 + 0.94 * u, 0.24 + 0.74 * v);
                    on(face, u, v).lerp(on(-face, u, v), 0.34) * 0.001
                };
                sheet(c.tris, MEAT, 60, 120, |u, v| {
                    let n = bent(sole, u.clamp(0.02, 0.98), v.clamp(0.01, 0.99));
                    let out = self.swim.way(Plan::out(fin) * face);
                    let n = if n.dot(out) < 0.0 { -n } else { n };
                    let warm = 0.15 * noise(vec2(u * 9.0, v * 14.0));
                    let tan = vec3(0.210, 0.085, 0.065) * (1.0 + warm);
                    let mut q = corner(sole(u, v), n, tan);
                    q.uv = vec2(u * 1.8, v * 60.0);
                    q
                });
            }
            let mut plate = |from: Vec2, to: Vec2, wide: [f32; 2], waist: f32, full: f32| {
                let place = |s: f32, t: f32| {
                    let q = from.lerp(to, t);
                    let (sa, ca) = (s * TAU).sin_cos();
                    let round = (1.0 - (2.0 * t - 1.0).abs().powi(9)).max(0.0).sqrt();
                    let thin = 1.0 - waist * (t * PI).sin().powi(2);
                    let half = (wide[0] + (wide[1] - wide[0]) * t) * thin * round;
                    let u = (q.x + half * ca.signum() * ca.abs().powf(0.75)).clamp(0.02, 0.98);
                    let up = 0.5 + 0.5 * full * sa.signum() * sa.abs().powf(0.7) * round;
                    on(-1.0, u, q.y).lerp(on(1.0, u, q.y), up) * 0.001
                };
                sheet(c.tris, BONE, 48, 40, |s, t| {
                    let n = bent(place, s, t.clamp(0.02, 0.98));
                    let core = (place(0.0, t) + place(0.5, t)) * 0.5;
                    let out = place(s, t) - core;
                    let n = if n.dot(out) < 0.0 { -n } else { n };
                    let mut q = corner(place(s, t), n, IVORY);
                    q.uv = vec2(s * 2.0, t * 24.0);
                    q
                });
            };
            plate(
                vec2(0.46, 0.100),
                vec2(0.45, 0.285),
                [0.17, 0.27],
                0.22,
                0.95,
            );
            plate(
                vec2(0.27, 0.295),
                vec2(0.27, 0.465),
                [0.17, 0.18],
                0.16,
                0.90,
            );
            plate(
                vec2(0.64, 0.295),
                vec2(0.65, 0.465),
                [0.14, 0.13],
                0.24,
                0.86,
            );
            plate(vec2(0.84, 0.275), vec2(0.88, 0.335), [0.05, 0.03], 0.0, 0.8);
            for (u, v, half) in [
                (0.17f32, 0.498f32, 0.055f32),
                (0.31, 0.492, 0.065),
                (0.46, 0.500, 0.062),
                (0.61, 0.493, 0.062),
                (0.75, 0.500, 0.050),
            ] {
                plate(
                    vec2(u, v - 0.021),
                    vec2(u, v + 0.021),
                    [half, half],
                    -0.12,
                    0.82,
                );
            }
            // Five fingers; the second and the third are long.
            let fingers = [
                (0.10f32, 2usize, 0.625f32, 0.055f32),
                (0.28, 7, 0.955, 0.086),
                (0.48, 6, 0.910, 0.084),
                (0.67, 4, 0.770, 0.074),
                (0.83, 2, 0.640, 0.055),
            ];
            for (u, count, end, half) in fingers {
                let sum: f32 = (0..count).map(|j| 1.0 - 0.075 * j as f32).sum();
                let mut v = 0.533;
                for j in 0..count {
                    let long = (end - 0.533) * (1.0 - 0.075 * j as f32) / sum;
                    let lean = |v: f32| u + (u - 0.42) * 0.22 * (v - 0.5);
                    let small = |k: f32| half * (1.0 - 0.45 * k / count as f32);
                    plate(
                        vec2(lean(v), v),
                        vec2(lean(v + long), v + long * 0.86),
                        [small(j as f32), small(j as f32 + 0.8)],
                        0.20,
                        0.80,
                    );
                    v += long;
                }
            }
            // The ball of the shoulder.
            let head = self.w(arm.x + 12.0, arm.y + 8.0, (arm.z - 6.0) * side);
            let stout = mid(1.0, 0.2).distance(mid(0.0, 0.2)) / 55.0;
            c.rod(
                BONE,
                IVORY,
                &[head, mid(0.46, 0.05), mid(0.46, 0.13)],
                |_| 8.0 * stout.sqrt(),
            );
            c.egg(
                BONE,
                IVORY,
                head,
                axes(10.0, 9.5, 9.0).map(|h| h * stout.max(1.0).sqrt()),
                0.03,
            );
            for k in 0..7 {
                let u = 0.20 + 0.60 * k as f32 / 6.0;
                c.rod(
                    SOFT,
                    SINEW * 0.9,
                    &[mid(u, 0.28), mid(u, 0.5), mid(u, 0.88)],
                    |t| 1.3 * (1.0 - 0.6 * t),
                );
            }
            for k in 0..5 {
                let u = 0.24 + 0.13 * k as f32;
                c.meat(
                    RED * 1.15,
                    &[mid(u, 0.12), mid(u, 0.26), mid(u * 0.9 + 0.05, 0.44)],
                    2.7 * stout.max(1.0),
                );
            }
            return;
        }
        for face in [1.0f32, -1.0] {
            let at = |u: f32, v: f32| {
                let (u, v) = (0.05 + 0.90 * u, 0.98 * v);
                on(face, u, v).lerp(on(-face, u, v), 0.14) * 0.001
            };
            sheet(c.tris, MEAT, 60, 160, |u, v| {
                let n = bent(at, u.clamp(0.02, 0.98), v.clamp(0.01, 0.99));
                let out = self.swim.way(Plan::out(fin) * face);
                let n = if n.dot(out) < 0.0 { -n } else { n };
                let warm = 0.10 * noise(vec2(u * 9.0, v * 4.0));
                let mut q = corner(at(u, v), n, SINEW.lerp(vec3(0.55, 0.36, 0.28), 0.25 + warm));
                q.uv = vec2(u * 1.8 + 0.6 * v, v * 120.0);
                q
            });
        }
        if let Fin::Fluke(side) = fin {
            for k in 0..12 {
                let t = k as f32 / 11.0;
                let u = 0.10 + 0.80 * t;
                let from = self.w(900.0 + 24.0 * t, self.chord(912.0) + 7.0, 4.0 * side);
                c.rod(
                    SOFT,
                    SINEW * 1.05,
                    &[
                        from,
                        on(1.0, u, 0.12),
                        on(1.0, u, 0.40),
                        on(1.0, u * 0.8 + 0.1, 0.72),
                    ],
                    |t| 1.6 * (1.0 - 0.75 * t),
                );
                if deep && k % 3 == 0 {
                    self.paired(
                        c,
                        &[
                            on(1.0, 0.35 + 0.1 * t, 0.03),
                            on(1.0, u, 0.25) + Vec3::Y * 0.8,
                            on(1.0, u, 0.60) + Vec3::Y * 0.4,
                            on(1.0, u * 0.8 + 0.1, 0.90),
                        ],
                    );
                }
            }
        }
        if deep && fin == Fin::Back {
            for k in 0..5 {
                let u = 0.15 + 0.17 * k as f32;
                self.paired(
                    c,
                    &[
                        on(1.0, u, 0.02) + Vec3::Z,
                        on(1.0, u, 0.35) + Vec3::Z,
                        on(1.0, u * 0.9 + 0.05, 0.85) + Vec3::Z * 0.6,
                    ],
                );
            }
        }
    }

    /// An artery inside a sleeve of veins, which keeps the heat in the body.
    #[allow(clippy::unused_self)]
    fn paired(&self, c: &mut Clay, way: &[Vec3]) {
        c.rod(SOFT, ARTERY, way, |t| 1.0 * (1.0 - 0.7 * t));
        for o in [1.5f32, -1.5] {
            let beside: Vec<Vec3> = way.iter().map(|p| *p + Vec3::X * o).collect();
            c.rod(SOFT, VEIN, &beside, |t| 0.75 * (1.0 - 0.7 * t));
        }
    }

    #[allow(clippy::too_many_lines)]
    fn organs(&self, c: &mut Clay) {
        let gut = vec3(0.56, 0.29, 0.22);
        let nape = self.kind.nape;
        let p = |x: f32, h: f32, r: f32| self.within(x, h, r);
        // Half sizes in shares of the body there.
        let size = |x: f32, a: f32, b: f32, d: f32| {
            let [top, low, wide] = self.section(x);
            [
                Vec3::X * a,
                Vec3::Y * (b * ((top - low) * 0.5 - 13.0)),
                Vec3::Z * (d * (wide - 13.0)),
            ]
        };
        // Tongue.
        // Short and far back in a sperm whale.
        let (x, long) = if self.plan.coat == Coat::Sperm {
            (nape * 0.72, 0.13)
        } else {
            (nape * 0.42, 0.26)
        };
        c.egg(
            SOFT,
            vec3(0.52, 0.22, 0.20),
            self.w(x, self.lip(x) - 4.0, 0.0),
            axes(nape * long, 4.2, self.section(x)[2] * 0.52),
            0.04,
        );
        // The voice box reaches up into the nose like the beak of a goose, so
        // it can breathe and swallow at once.
        c.egg(
            SOFT,
            vec3(0.60, 0.55, 0.45),
            p(nape * 1.04, -0.36, 0.0),
            axes(12.0, 10.0, 10.0),
            0.10,
        );
        for i in 0..11 {
            c.egg(
                SOFT,
                vec3(0.62, 0.56, 0.46),
                p(nape * 1.04 + 9.0 + 3.2 * i as f32, -0.34, 0.02),
                axes(1.6, 9.0, 9.5),
                0.0,
            );
        }
        c.rod(
            SOFT,
            gut * 0.92,
            &[
                p(nape * 0.98, -0.42, -0.05),
                p(260.0, -0.02, -0.04),
                p(320.0, 0.04, 0.0),
                p(368.0, 0.0, 0.10),
            ],
            |t| 5.0 - 0.6 * t,
        );
        // Lungs in one piece each.
        for s in [1.0f32, -1.0] {
            let way: Vec<Vec3> = [
                (216.0, -0.02, 0.42),
                (250.0, 0.12, 0.56),
                (300.0, 0.18, 0.62),
                (360.0, 0.24, 0.62),
                (415.0, 0.31, 0.55),
                (452.0, 0.38, 0.45),
            ]
            .map(|(x, h, r): (f32, f32, f32)| p(x, h, r * s))
            .to_vec();
            c.rod(SOFT, vec3(0.62, 0.27, 0.26), &way, |t| {
                25.0 * (1.0 - (2.0 * t - 1.0).abs().powf(3.0)).max(0.0).powf(0.55)
                    * (1.0 - 0.40 * t)
                    * (1.0 + 0.010 * (t * 60.0).sin())
            });
        }
        // Heart, broad and flat.
        let heart = p(252.0, -0.52, 0.22);
        c.egg(
            SOFT,
            vec3(0.36, 0.030, 0.026),
            heart,
            [vec3(24.0, 8.0, 0.0), vec3(-5.0, 19.0, 0.0), Vec3::Z * 21.0],
            0.05,
        );
        for (d, half, colour) in [
            (
                vec3(-12.0, 14.0, 7.0),
                axes(13.0, 9.0, 12.0),
                vec3(0.29, 0.026, 0.030),
            ),
            (
                vec3(12.0, 15.0, 7.0),
                axes(11.0, 8.0, 11.0),
                vec3(0.25, 0.028, 0.038),
            ),
        ] {
            c.egg(SOFT, colour, heart + d, half, 0.12);
        }
        let skin = |u: f32, v: f32| {
            let (sv, cv) = (v * PI).sin_cos();
            let (su, cu) = (u * TAU).sin_cos();
            heart
                + (vec3(24.0, 8.0, 0.0) * cu * sv
                    + vec3(-5.0, 19.0, 0.0) * cv
                    + Vec3::Z * 21.0 * su * sv)
                    * 1.04
        };
        c.rod(
            SOFT,
            FAT,
            &[0.42f32, 0.34, 0.25, 0.16, 0.08].map(|u| skin(u, 0.29)),
            |t| 0.3 + 1.4 * (t * PI).sin(),
        );
        for (u, colour) in [
            (0.32f32, ARTERY * 1.2),
            (0.29, VEIN * 1.2),
            (0.20, ARTERY * 1.2),
        ] {
            c.rod(
                SOFT,
                colour,
                &[
                    skin(u, 0.31),
                    skin(u - 0.04, 0.48),
                    skin(u - 0.10, 0.70),
                    skin(u - 0.12, 0.86),
                ],
                |t| 1.2 - 0.7 * t,
            );
            for k in 0..4 {
                let v = 0.40 + 0.10 * k as f32;
                let o = if k % 2 == 0 { 0.07 } else { -0.07 };
                c.rod(
                    SOFT,
                    colour,
                    &[
                        skin(u - 0.02, v),
                        skin(u - 0.03 + o * 0.6, v + 0.07),
                        skin(u - 0.05 + o, v + 0.16),
                    ],
                    |t| 0.65 - 0.4 * t,
                );
            }
        }
        // The midriff, leaning far back.
        let dome = |u: f32, v: f32| {
            let r = 2.0 * v - 1.0;
            let x = 296.0 + 150.0 * u - 16.0 * (u * PI).sin() * (1.0 - r * r);
            p(x, -0.92 + 1.18 * u.powf(1.2), 0.93 * r) * 0.001
        };
        for face in [1.0f32, -1.0] {
            sheet(c.tris, MEAT, 90, 60, |u, v| {
                let n = bent(dome, u.clamp(0.01, 0.99), v.clamp(0.01, 0.99));
                let n = if n.x * face < 0.0 { -n } else { n };
                let pale = smooth(0.26, 0.10, (vec2(u, v) - vec2(0.55, 0.5)).length());
                let mut q = corner(
                    dome(u, v) + n * 0.0006,
                    n,
                    (RED * 1.2).lerp(SINEW, 0.8 * pale),
                );
                q.uv = vec2(v * 2.4, u * 128.0);
                q
            });
        }
        // Liver of two lobes, no gall.
        for (at, half) in [
            (p(352.0, -0.44, 0.34), size(352.0, 34.0, 0.36, 0.42)),
            (p(354.0, -0.36, -0.36), size(354.0, 37.0, 0.42, 0.46)),
        ] {
            c.egg(SOFT, vec3(0.225, 0.045, 0.030), at, half, 0.09);
        }
        // The rooms of its stomach.
        c.egg(
            SOFT,
            gut * 1.05,
            p(398.0, -0.14, 0.34),
            size(398.0, 19.0, 0.27, 0.32),
            0.05,
        );
        c.egg(
            SOFT,
            vec3(0.58, 0.21, 0.165),
            p(424.0, -0.34, 0.34),
            size(424.0, 18.0, 0.28, 0.33),
            0.08,
        );
        c.rod(
            SOFT,
            gut,
            &[
                p(428.0, -0.62, 0.40),
                p(410.0, -0.76, 0.48),
                p(390.0, -0.72, 0.55),
                p(377.0, -0.56, 0.60),
            ],
            |t| 6.0 + 3.0 * (t * 3.0 * PI).sin().abs(),
        );
        c.rod(
            SOFT,
            vec3(0.62, 0.37, 0.25),
            &[
                p(377.0, -0.54, 0.62),
                p(388.0, -0.38, 0.70),
                p(410.0, -0.50, 0.70),
            ],
            |t| 5.6 - 1.6 * t,
        );
        // Spleens like cherries, the largest first.
        for (x, h, r) in [
            (404.0f32, 0.14f32, 7.0f32),
            (416.0, 0.08, 3.2),
            (424.0, 0.02, 2.2),
        ] {
            c.egg(
                SOFT,
                vec3(0.20, 0.018, 0.034),
                p(x, h, 0.62),
                axes(r, r * 0.9, r * 0.7),
                0.05,
            );
        }
        // Gut without a blind end, the same all the way.
        for layer in 0..4 {
            let l = layer as f32;
            let turns = 12;
            let mut way = Vec::new();
            for i in 0..=turns {
                let t = i as f32 / turns as f32;
                let x = 446.0 + 4.0 * l + 138.0 * t;
                let down = i % 2 == 0;
                let sway = 0.11 * noise(vec2(i as f32 * 2.3 + 0.4, l * 5.0 + 0.7));
                let h = if down {
                    -0.80 + 0.04 * l
                } else {
                    -0.05 - 0.06 * l
                } + sway;
                let r = 0.66 - 0.36 * l;
                let aside = 4.0 * noise(vec2(i as f32 * 1.7 + 9.3, l * 3.0));
                let turn = if down { 0.07 } else { -0.07 };
                way.push(p(x - 4.0 + aside, h + turn, r));
                way.push(p(x + 4.0 + aside, h, r + 0.02));
            }
            let line = Bow::new(&way);
            for part in 0..8 {
                let piece: Vec<Vec3> = (0..=28)
                    .map(|i| line.at((part as f32 + i as f32 / 28.0) / 8.0))
                    .collect();
                c.rod(
                    SOFT,
                    gut.lerp(vec3(0.60, 0.22, 0.18), 0.22 * l),
                    &piece,
                    |t| 5.6 + 0.24 * (t * 60.0).sin(),
                );
            }
        }
        c.rod(
            SOFT,
            gut * 0.82,
            &[
                p(530.0, 0.06, 0.22),
                p(580.0, -0.02, 0.18),
                p(625.0, -0.35, 0.08),
                p(655.0, -0.92, 0.0),
            ],
            |t| 6.6 - 2.0 * t + 0.4 * (t * 50.0).sin(),
        );
        // Kidneys like bunches of grapes.
        for s in [1.0f32, -1.0] {
            for i in 0..150 {
                let t = (i as f32 + 0.5) / 150.0;
                let a = i as f32 * 2.399;
                let (x, r) = (478.0 + 88.0 * t, 11.0 * (4.0 * t * (1.0 - t)).powf(0.4));
                c.egg(
                    SOFT,
                    vec3(0.29, 0.040, 0.034) * (1.0 + 0.10 * noise(vec2(i as f32, s))),
                    self.w(
                        x,
                        self.chord(x) - 24.0 + r * a.sin(),
                        (20.0 + 0.8 * r * a.cos()) * s,
                    ),
                    axes(3.7, 3.1, 3.1),
                    0.0,
                );
            }
            c.rod(
                SOFT,
                vec3(0.62, 0.50, 0.37),
                &[
                    self.w(545.0, self.chord(545.0) - 34.0, 16.0 * s),
                    p(590.0, -0.22, 0.20 * s),
                    p(618.0, -0.52, 0.10 * s),
                ],
                |_| 1.5,
            );
        }
        c.egg(
            SOFT,
            vec3(0.58, 0.37, 0.30),
            p(622.0, -0.62, 0.04),
            axes(15.0, 7.0, 7.5),
            0.04,
        );
    }

    #[allow(clippy::too_many_lines)]
    fn vessels(&self, c: &mut Clay) {
        let p = |x: f32, h: f32, r: f32| self.within(x, h, r);
        let nape = self.kind.nape;
        let eye = self.eye();
        let line = |dy: f32, from: f32, to: f32, z: f32| -> Vec<Vec3> {
            (0..=24)
                .map(|i| {
                    let x = from + (to - from) * i as f32 / 24.0;
                    let thin = 1.0 - 0.6 * smooth(680.0, 960.0, x);
                    self.w(x, self.chord(x) + dy * thin, z * thin)
                })
                .collect()
        };
        c.rod(
            SOFT,
            ARTERY,
            &[
                p(249.0, -0.34, 0.26),
                p(246.0, -0.10, 0.26),
                p(258.0, 0.10, 0.20),
                self.w(284.0, self.chord(284.0) - 17.0, 7.0),
                self.w(306.0, self.chord(306.0) - 14.0, 3.0),
            ],
            |t| 6.2 - 1.8 * t,
        );
        c.rod(SOFT, ARTERY, &line(-14.0, 302.0, 965.0, 3.0), |t| {
            4.4 * (1.0 - 0.78 * t)
        });
        c.rod(SOFT, VEIN, &line(-20.0, 430.0, 960.0, 7.0), |t| {
            4.6 * (1.0 - 0.78 * t)
        });
        c.rod(
            SOFT,
            VEIN,
            &[
                self.w(430.0, self.chord(430.0) - 20.0, 7.0),
                p(390.0, 0.02, 0.10),
                p(330.0, -0.12, 0.14),
                p(268.0, -0.32, 0.24),
            ],
            |_| 4.8,
        );
        c.rod(
            SOFT,
            vec3(0.16, 0.070, 0.190),
            &[
                p(242.0, -0.34, 0.36),
                p(246.0, -0.20, 0.40),
                p(262.0, -0.08, 0.44),
                p(286.0, 0.04, 0.48),
            ],
            |t| 5.4 - 2.2 * t,
        );
        let arm = self.arm();
        for s in [1.0f32, -1.0] {
            for (dy, colour, r) in [(0.0f32, ARTERY, 2.6f32), (-7.0, VEIN, 2.9)] {
                let down = Vec3::Y * dy;
                c.rod(
                    SOFT,
                    colour,
                    &[
                        p(246.0, -0.12, 0.22 * s) + down,
                        p(nape * 1.12, -0.28, 0.34 * s) + down,
                        self.w(nape * 0.86, eye.y - 9.0, eye.z * 0.72 * s) + down,
                        self.w(nape * 0.5, self.lip(nape * 0.5) - 6.0, eye.z * 0.55 * s)
                            + down * 0.3,
                        self.w(nape * 0.18, self.lip(nape * 0.18) - 4.5, eye.z * 0.22 * s)
                            + down * 0.1,
                    ],
                    |t| r * (1.0 - 0.75 * t),
                );
                c.rod(
                    SOFT,
                    colour,
                    &[
                        self.w(nape * 0.87, eye.y - 8.0, eye.z * 0.7 * s) + down,
                        self.w(nape * 0.72, eye.y + 14.0, eye.z * 0.80 * s) + down * 0.3,
                        self.w(nape * 0.45, self.lip(nape * 0.45) + 14.0, eye.z * 0.60 * s)
                            + down * 0.3,
                    ],
                    |t| r * 0.55 * (1.0 - 0.7 * t),
                );
                c.rod(
                    SOFT,
                    colour,
                    &[
                        p(248.0, -0.10, 0.26 * s) + down,
                        self.w(arm.x + 12.0, arm.y + 22.0, (arm.z - 22.0) * s) + down,
                        self.w(arm.x + 18.0, arm.y - 6.0, (arm.z + 2.0) * s) + down * 0.4,
                        self.swim
                            .at(self.plan.fin(Fin::Flipper(s), 1.0, 0.45, 0.45))
                            * 1000.0
                            + down * 0.3,
                        self.swim
                            .at(self.plan.fin(Fin::Flipper(s), 1.0, 0.45, 0.85))
                            * 1000.0
                            + down * 0.2,
                    ],
                    |t| r * 0.85 * (1.0 - 0.7 * t),
                );
            }
            for i in 0..26 {
                let x = nape + 44.0 + 18.0 * i as f32;
                let end = if x < 455.0 { 0.63 } else { 0.70 };
                for (o, colour) in [(0.0f32, ARTERY), (2.2, VEIN)] {
                    let far = self.wall(x + 12.0, end, 17.0);
                    c.rod(
                        SOFT,
                        colour,
                        &[
                            self.w(x + o, self.chord(x) - 13.0, 4.0 * s),
                            self.w(x + 3.0 + o, self.chord(x) - 6.0, 17.0 * s),
                            self.w(far.x + o, far.y, far.z * s),
                        ],
                        |t| 1.1 - 0.6 * t,
                    );
                }
            }
            // The wonder nets under the spine.
            for i in 0..60 {
                let r = |k: f32| noise(vec2(i as f32 * 1.93 + 0.4, k * 7.1 + 3.0 * s));
                let x = nape + 36.0 + 170.0 * (i as f32 + 0.5) / 60.0;
                let way: Vec<Vec3> = (0..7)
                    .map(|j| {
                        let j = j as f32;
                        self.w(
                            x + 11.0 * r(j),
                            self.chord(x) - 8.0 + 6.0 * r(j + 11.0),
                            (18.0 + 8.0 * r(j + 23.0)) * s,
                        )
                    })
                    .collect();
                c.rod(SOFT, ARTERY * 1.15, &way, |_| 1.0);
            }
        }
        for k in 0..9 {
            let x = 446.0 + 15.0 * k as f32;
            for (o, colour) in [(0.0f32, ARTERY), (2.8, VEIN)] {
                c.rod(
                    SOFT,
                    colour,
                    &[
                        self.w(438.0 + o, self.chord(438.0) - 15.0, 6.0),
                        p((x + 438.0) * 0.5 + o, 0.18, 0.54),
                        p(x + o, -0.06, 0.78),
                        p(x + 3.0 + o, -0.36, 0.86),
                    ],
                    |t| 1.4 - 0.85 * t,
                );
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn nerves(&self, c: &mut Clay) {
        let nape = self.kind.nape;
        let half = self.kind.brain;
        let crown = self.section(nape * 0.86)[0] - 15.0;
        let mid = vec3(nape * 0.86, crown - half.y - 7.0, 0.0);
        let eye = self.eye();
        let brain = vec3(0.64, 0.44, 0.38);
        for s in [1.0f32, -1.0] {
            let o = half.z * 0.46;
            c.egg(
                SOFT,
                brain,
                self.w(mid.x - 1.0, mid.y, o * s),
                axes(half.x, half.y, half.z * 0.54),
                0.05,
            );
            c.egg(
                SOFT,
                brain * 0.9,
                self.w(mid.x + half.x * 0.55, mid.y - half.y * 0.75, o * 0.9 * s),
                axes(half.x * 0.52, half.y * 0.45, half.z * 0.42),
                0.05,
            );
            // Folds, more and finer than ours.
            for k in 0..17 {
                let x = -0.93 + 1.86 * k as f32 / 16.0;
                let way: Vec<Vec3> = (0..=11)
                    .map(|j| {
                        let a = PI * (0.05 + 0.88 * j as f32 / 11.0);
                        let x = x + 0.09 * (j as f32 * 2.1 + k as f32).sin();
                        let round = (1.0 - x * x).max(0.03).sqrt();
                        self.w(
                            mid.x - 1.0 + half.x * x,
                            mid.y + half.y * round * a.cos(),
                            (o + half.z * 0.54 * round * a.sin()) * s,
                        )
                    })
                    .collect();
                c.rod(SOFT, brain * 1.06, &way, |_| half.x * 0.066);
            }
            let from = vec3(mid.x, mid.y - half.y, half.z * 0.35);
            let ways = [
                vec![
                    vec3(eye.x + 10.0, eye.y + 4.0, eye.z * 0.6),
                    eye - Vec3::Z * 3.0,
                ],
                vec![
                    vec3(nape * 0.66, eye.y + 6.0, eye.z * 0.80),
                    vec3(nape * 0.38, self.lip(nape * 0.38) + 7.0, eye.z * 0.50),
                    vec3(nape * 0.12, self.lip(nape * 0.12) + 4.0, eye.z * 0.18),
                ],
                vec![
                    vec3(nape * 0.80, eye.y - 7.0, eye.z * 0.85),
                    vec3(nape * 0.45, self.lip(nape * 0.45) - 7.0, eye.z * 0.62),
                    vec3(nape * 0.14, self.lip(nape * 0.14) - 5.0, eye.z * 0.20),
                ],
            ];
            for way in ways {
                let way: Vec<Vec3> = std::iter::once(from)
                    .chain(way)
                    .map(|p| self.w(p.x, p.y, p.z * s))
                    .collect();
                c.rod(SOFT, NERVE, &way, |t| 1.5 - 0.9 * t);
            }
            // The nerve of hearing, thicker than any other of any animal.
            c.rod(
                SOFT,
                NERVE * 1.1,
                &[
                    self.w(mid.x + 4.0, mid.y - half.y, half.z * 0.3 * s),
                    self.w(nape * 0.88, mid.y - half.y - 7.0, eye.z * 0.36 * s),
                    self.w(nape * 0.87, mid.y - half.y - 13.0, eye.z * 0.48 * s),
                ],
                |_| 2.3,
            );
            c.rod(
                SOFT,
                NERVE,
                &[
                    self.w(from.x + 6.0, from.y, from.z * s),
                    self.within(nape * 1.15, -0.12, 0.42 * s),
                    self.within(290.0, -0.10, 0.44 * s),
                    self.within(380.0, -0.02, 0.44 * s),
                    self.within(430.0, -0.10, 0.54 * s),
                ],
                |t| 1.4 - 0.8 * t,
            );
            let arm = self.arm();
            for k in 0..5 {
                let k = k as f32;
                let x = nape + 8.0 + 5.5 * k;
                let fin = |v: f32| {
                    self.swim
                        .at(self.plan.fin(Fin::Flipper(s), 1.0, 0.22 + 0.14 * k, v))
                        * 1000.0
                };
                c.rod(
                    SOFT,
                    NERVE,
                    &[
                        self.w(x, self.chord(x), 6.0 * s),
                        self.w(
                            arm.x - 4.0 + 3.0 * k,
                            arm.y + 34.0 - 1.5 * k,
                            (arm.z - 20.0) * s,
                        ),
                        self.w(arm.x + 10.0 + 2.0 * k, arm.y, arm.z * s),
                        fin(0.40),
                        fin(0.80),
                    ],
                    |t| 1.7 - 1.1 * t,
                );
            }
            for i in 0..34 {
                let x = nape + 42.0 + 17.5 * i as f32;
                let far = self.wall(x + 14.0, 0.67, 16.0);
                c.rod(
                    SOFT,
                    NERVE,
                    &[
                        self.w(x, self.chord(x) + 9.0, s),
                        self.w(x + 4.0, self.chord(x) + 2.0, 14.0 * s),
                        self.w(far.x, far.y, far.z * s),
                    ],
                    |t| 0.95 - 0.5 * t,
                );
            }
        }
        let cord: Vec<Vec3> = (0..=30)
            .map(|i| {
                let x = nape - 6.0 + (840.0 - nape) * i as f32 / 30.0;
                let up = 10.0 * (1.0 - 0.6 * smooth(620.0, 850.0, x));
                self.w(x, self.chord(x) + up, 0.0)
            })
            .collect();
        c.rod(SOFT, NERVE, &cord, |t| 2.8 * (1.0 - 0.7 * t));
    }
}

/// The face of the cut through the tail.
fn band_cap(f: &Frame, c: &mut Clay, x: f32, s: f32) {
    let rim = |u: f32, v: f32| {
        let p = f.wall(x, u, 9.0);
        let mid = vec3(x, f.chord(x), 0.0);
        let q = mid + (p - mid) * v;
        f.w(q.x, q.y, q.z * s) * 0.001
    };
    let n = f.swim.way(Vec3::NEG_X);
    sheet(c.tris, MEAT, 120, 60, |u, v| {
        let ring = (v * 9.0 + 0.8 * noise(vec2(u * 9.0, v * 5.0))).fract();
        let seam = (2.0 * ring - 1.0).abs().powi(8);
        let mut q = corner(rim(u, v), n, (RED * 1.1).lerp(SINEW, 0.30 * seam));
        q.uv = vec2(v * 2.0 + u, u * 90.0);
        q
    });
}
