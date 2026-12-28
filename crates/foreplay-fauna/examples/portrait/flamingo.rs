//! An American flamingo wading at the edge of a lagoon, in millimetres. It
//! looks along +z, its left is +x. The outline of head, neck, body and legs is
//! measured from a photograph in the public domain (iNaturalist 100529159,
//! CC0), the lengths of bill, shank and wing are AVONET's.

use crate::down::{BARB, fluff};
use crate::eye::{self, AnimalEye};
use crate::flamingo_inside;
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{hash, noise, quilt, tube};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::{Feather3, Loft, Slice, Vane, coat};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const UPPER: u16 = 2;
const LOWER: u16 = 3;
const LEG: u16 = 6;
const WEB: u16 = 7;
const CLAW: u16 = 8;
const SAND: u16 = 9;
const WATER: u16 = 11;
const LID: u16 = 12;
const CHEEK: u16 = 13;
const PLUME: u16 = 64;

const BREAST: u8 = 0;
const BACK: u8 = 1;
const PLUMES: u8 = 2;
const QUILL: u8 = 3;
const TAIL: u8 = 4;
const THIGH: u8 = 5;

const CORAL: Vec3 = Vec3::new(0.72, 0.232, 0.168);
const PALE: Vec3 = Vec3::new(0.77, 0.546, 0.476);
const FLAME: Vec3 = Vec3::new(0.74, 0.132, 0.068);

/// Millimetres for a dot of the photograph.
const DOT: f32 = 1.05;

/// A dot of the photograph in the middle plane of the bird.
pub fn at(x: f32, y: f32) -> Vec3 {
    vec3(0.0, 180.0 - y, 330.0 - x) * DOT
}

/// The same for the close picture of the head.
fn near(x: f32, y: f32) -> Vec3 {
    at(x / 4.41 + 19.4, y / 4.41 + 14.5)
}

fn slice(at: Vec3, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at,
        up: up * DOT,
        down: down * DOT,
        wide: wide * DOT,
    }
}

/// Head and neck, from the root of the bill into the chest.
fn neck() -> Loft {
    let s = |x: f32, y: f32, up: f32, down: f32, wide: f32| slice(at(x, y), up, down, wide);
    Loft::new(
        &[
            s(97.0, 72.0, 13.0, 14.0, 13.0),
            s(106.0, 71.0, 21.7, 19.0, 16.5),
            s(118.0, 69.0, 28.0, 25.0, 20.0),
            s(132.0, 69.0, 31.0, 29.0, 21.5),
            s(147.0, 74.0, 28.0, 28.0, 20.5),
            s(161.0, 85.0, 23.0, 23.0, 18.0),
            s(172.0, 101.0, 17.5, 18.0, 15.5),
            s(177.0, 121.0, 14.5, 15.0, 13.8),
            s(175.0, 146.0, 13.5, 14.0, 13.0),
            s(164.0, 174.0, 13.5, 14.0, 13.0),
            s(143.0, 204.0, 14.0, 14.5, 13.4),
            s(124.0, 233.0, 15.0, 15.0, 14.2),
            s(119.0, 262.0, 16.0, 16.0, 15.2),
            s(130.0, 287.0, 17.5, 17.5, 16.6),
            s(153.0, 303.0, 19.5, 19.5, 18.4),
            s(182.0, 303.0, 22.5, 22.0, 21.5),
            s(210.0, 288.0, 29.0, 28.0, 27.0),
            s(236.0, 262.0, 40.0, 36.0, 36.0),
            s(262.0, 232.0, 46.0, 40.0, 42.0),
        ],
        Vec3::Y,
    )
}

/// Chest, back, shut wings and tail in one.
fn trunk() -> Loft {
    let s = |x: f32, y: f32, up: f32, down: f32, wide: f32| slice(at(x, y), up, down, wide);
    Loft::new(
        &[
            s(198.0, 207.0, 1.5, 1.5, 1.5),
            s(201.0, 206.0, 24.0, 28.0, 23.0),
            s(218.0, 200.0, 62.0, 62.0, 48.0),
            s(242.0, 192.0, 83.0, 84.0, 62.0),
            s(275.0, 183.0, 92.0, 88.0, 70.0),
            s(315.0, 176.0, 91.0, 84.0, 73.0),
            s(360.0, 172.0, 86.0, 86.0, 70.0),
            s(405.0, 171.0, 73.0, 74.0, 60.0),
            s(450.0, 175.0, 53.0, 52.0, 45.0),
            s(500.0, 186.0, 35.0, 32.0, 32.0),
            s(560.0, 208.0, 21.0, 18.0, 22.0),
            s(620.0, 238.0, 12.0, 9.0, 13.0),
            s(690.0, 273.0, 4.0, 3.0, 6.0),
        ],
        Vec3::Y,
    )
}

const BALL: f32 = 7.6;

fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.75,
        pitch: (0.35 + 0.006 * long).min(0.9),
        slant: 1.1,
        loose,
        shaft: 0.12 + 0.004 * long,
        down: 0.22,
        point: 0.0,
    }
}

fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2], seed: u64) -> Feather3 {
    Feather3 {
        vane,
        root,
        aim: 0.0,
        rise,
        sunk: true,
        dome: 0.08,
        kind,
        seed,
    }
}

fn dress(body: &Loft) -> Vec<Feather3> {
    let mut all = coat(body, 31, [0.4, 430.0], |a, r, _| {
        let q = r.abs();
        let low = smooth(1.75, 2.3, q);
        let back = smooth(45.0, 120.0, a) * (1.0 - low);
        let long =
            20.0 + 14.0 * smooth(10.0, 80.0, a) + 62.0 * back + 22.0 * low * smooth(60.0, 200.0, a);
        let long = long * (1.0 - 0.35 * smooth(330.0, 420.0, a));
        let mut one = plume(
            vec2(a, r),
            if back > 0.45 { BACK } else { BREAST },
            vane(long, long * (0.27 - 0.08 * back), 0.9),
            [
                0.6,
                (2.2 + 0.030 * long) * (1.0 + 1.5 * back) * (0.6 + 0.8 * hash(a, r)),
            ],
            1,
        );
        // The long ones hang a little over the side.
        one.aim = r.signum()
            * ((0.42 * smooth(0.1, 0.9, q) + 0.5 * (hash(r, a) - 0.5)) * back
                - 0.25 * low * smooth(2.9, 2.4, q));
        Some(one)
    });
    let mut own = 5_000u64;
    let mut j = |k: f32| {
        own += 1;
        hash(own as f32 * 0.0137, k) - 0.5
    };
    for side in [1.0f32, -1.0] {
        // Black quills, nearly all hidden: a dark edge under the plumes.
        for i in 0..7 {
            let t = i as f32 / 6.0;
            let mut f = vane(165.0 + 60.0 * t, 11.0, 0.08);
            f.tip = 0.3;
            f.shaft = 0.9;
            let mut one = plume(
                vec2(238.0 + 26.0 * t, side * (1.96 - 0.10 * t)),
                QUILL,
                f,
                [8.0, 3.0],
                900 + i,
            );
            one.aim = -side * 0.05;
            all.push(one);
        }
        // Long flame coloured plumes from the shoulder feathers and the wing.
        for i in 0..70 {
            let t = i as f32 / 69.0;
            let long = 120.0 + 95.0 * t + 40.0 * j(1.0);
            let mut f = vane(long, 9.0 + 4.0 * j(2.0), 0.95);
            f.tip = 0.9;
            f.shaft = 0.55;
            let q = 0.16 + 1.62 * (i as f32 * 0.618_034).fract();
            let mut one = plume(
                vec2(196.0 + 150.0 * t + 24.0 * j(3.0), side * q),
                PLUMES,
                f,
                [4.0 + 3.0 * (1.0 - t) + 3.0 * j(5.0), 8.0 + 9.0 * j(6.0)],
                1_000 + i + if side > 0.0 { 0 } else { 200 },
            );
            one.aim = side * (0.20 * (1.0 - 0.6 * q) + 0.22 * j(4.0));
            all.push(one);
        }
    }
    for i in 0..12 {
        let t = i as f32 / 11.0 * 2.0 - 1.0;
        let mut f = vane(120.0 - 14.0 * t.abs(), 12.0, 0.3);
        f.tip = 0.4;
        f.shaft = 0.8;
        all.push(plume(vec2(396.0, 1.1 * t), TAIL, f, [1.0, 0.6], 1_900 + i));
    }
    all
}

/// Colour at `u` along a feather.
fn dye(f: &Feather3, u: f32) -> Vec3 {
    let own = hash(f.seed as f32 * 0.37 % 97.0, 5.0);
    let (a, r) = (f.root.x, f.root.y.abs());
    let tone = 0.90 + 0.20 * own;
    match f.kind {
        BREAST => {
            let far = smooth(40.0, 150.0, a) * smooth(1.6, 2.4, r);
            CORAL.lerp(
                PALE,
                (0.15 + 0.35 * own * smooth(20.0, 80.0, a) + 0.45 * far).min(0.85),
            ) * tone
        }
        BACK => {
            // Bleached by the sun towards the tips.
            let sun = smooth(1.5, 0.4, r) * 0.35 + 0.45 * own;
            let c = CORAL.lerp(PALE, 0.15 + 0.85 * own);
            c.lerp(vec3(0.80, 0.60, 0.53), sun * smooth(0.25, 0.9, u)) * tone
        }
        PLUMES => {
            let back = smooth(200.0, 330.0, a);
            let c = PALE.lerp(FLAME, (0.25 + 0.75 * back) * (0.25 + 0.75 * own));
            c.lerp(vec3(0.80, 0.42, 0.25), 0.45 * smooth(0.45, 1.0, u)) * tone
        }
        QUILL => vec3(0.014, 0.011, 0.012),
        TAIL => CORAL.lerp(PALE, 0.35) * tone,
        _ => vec3(0.78, 0.55, 0.47) * tone,
    }
}

pub struct Flamingo {
    pub tris: Vec<Tri>,
    /// Where the soles stand.
    pub feet: [Vec3; 2],
    feathers: Vec<Feather3>,
}

/// Where the skin of the head is bare: white from the bill to round the eye.
fn bare(a: f32, r: f32, eye: Vec2) -> f32 {
    foreplay_fauna::flamingo::lores(a, r, eye).0
}

fn shore(x: f32, z: f32) -> f32 {
    let p = vec2(x, z);
    // Falls away under the water behind the bird.
    let slope = 0.030 * (x + 95.0 + 40.0 * noise(vec2(z * 0.0016, 3.0)));
    let ripple = (p.dot(vec2(0.075, 0.018)) + 1.6 * noise(p * 0.012)).sin();
    let soft =
        4.5 * noise(p * 0.0075) + 1.5 * noise(p * 0.031) + 0.8 * noise(p * 0.12) + 1.3 * ripple;
    slope.clamp(-60.0, 26.0) + soft
}

/// Standing landmarks, in mm. The skin, skeleton and muscles use the same
/// knee and ankle. The hidden joints are estimates for this two-footed pose.
#[derive(Clone, Copy)]
pub(super) struct Leg {
    pub hip: Vec3,
    pub knee: Vec3,
    pub hock: Vec3,
    pub sole: Vec3,
}

const SHANK: f32 = 282.0;

fn standing_leg(side: f32, mut hock: Vec3, sole: Vec3) -> Leg {
    // Keep the footprint on the shore and the ankle above it, at one
    // tarsometatarsus from the toes. Its height in the photo is approximate.
    let run = (sole - hock).with_y(0.0);
    hock.y = sole.y + (SHANK * SHANK - run.length_squared()).sqrt();

    // Hip within the pelvis chosen to fit the two visible cuffs. Retain
    // the old femur length. Tibiotarsus estimated near the middle of
    // 285.6–304.3 mm for P. ruber (Howard 1955, USGS PP 264-J, p. 203).
    let hip = at(385.0, 154.0) + Vec3::X * (27.0 * side);
    let thigh = 76.87_f32;
    let shin = 295.0_f32;
    let x = 43.0 * side;
    let upper = thigh * thigh - (x - hip.x).powi(2);
    let lower = shin * shin - (x - hock.x).powi(2);
    // Intersect the two circles in the plane of the knee. It bends forward.
    let line = (hock - hip).with_x(0.0);
    let d = line.length();
    let along = (upper - lower + d * d) / (2.0 * d);
    let ahead = (upper - along * along).sqrt();
    let knee = hip.with_x(x) + (line * along + line.cross(Vec3::X) * ahead) / d;
    Leg { hip, knee, hock, sole }
}

fn stance() -> ([Leg; 2], f32) {
    let near_hock = at(345.0, 466.0) + Vec3::X * 30.0;
    let far_hock = at(492.0, 446.0) - Vec3::X * 26.0;
    let near_foot = near_hock + vec3(4.0, -SHANK, 6.0);
    let far_foot = far_hock + vec3(-3.0, -0.972 * SHANK, -0.234 * SHANK);
    let ground = near_foot.y;
    let lift = |p: Vec3| ground + shore(p.x, p.z) - shore(near_foot.x, near_foot.z);
    let feet = [near_foot, far_foot].map(|p| p.with_y(lift(p) + 5.0));
    let legs = [
        standing_leg(1.0, near_hock, feet[0]),
        standing_leg(-1.0, far_hock, feet[1]),
    ];
    (legs, ground)
}

#[test]
fn the_wading_legs_reach_the_ground_without_stretching() {
    let (legs, ground) = stance();
    for Leg { hip, knee, hock, sole } in legs {
        assert!((hip.distance(knee) - 76.87).abs() < 0.01);
        assert!((knee.distance(hock) - 295.0).abs() < 0.01);
        assert!((hock.distance(sole) - SHANK).abs() < 0.01);
        assert!(knee.z > hip.z && knee.y < hip.y && knee.y > hock.y);
        let near = legs[0].sole;
        let floor = ground + shore(sole.x, sole.z) - shore(near.x, near.z);
        assert!((sole.y - floor - 5.0).abs() < 0.01);
    }
}

impl Flamingo {
    /// `coat` is 2 with all its feathers, 1 down to the muscles, 0 opened.
    pub fn new(rng: &mut Rng, coat_: u8) -> Self {
        let whole = coat_ == 2;
        let (neck, body) = (neck(), trunk());
        let mut tris = Vec::new();
        // Near the eye of the photograph.
        let spot = near(440.0, 192.0);
        let mut eye_at = vec2(20.0, 1.2);
        let mut best = f32::MAX;
        for i in 0..80 {
            for k in 0..50 {
                let (a, r) = (i as f32 * 0.5, 0.7 + k as f32 * 0.02);
                let p = neck.at(a, r);
                let d = vec2(p.y - spot.y, p.z - spot.z).length();
                if d < best {
                    (best, eye_at) = (d, vec2(a, r));
                }
            }
        }
        if whole {
            let face = |u: f32, v: f32| {
                foreplay_fauna::flamingo::face_point(&neck, near, eye_at, u * 2.0 - 1.0, v * 20.0)
            };
            sheet(&mut tris, CHEEK, 200, 120, |u, v| {
                let (p, colour, _, uv) = face(u, v);
                let n = bent(|x, y| face(x, y).0, u, v);
                let out = neck.out(uv.x, uv.y);
                let mut c = corner(p, if n.dot(out) < 0.0 { -n } else { n }, colour);
                c.uv = vec2((1.0 - v * 20.0 / 14.0).max(0.0),
                    (((2.0 * u - 1.0).abs() * 32.0 - 4.0) / 28.0).max(0.0));
                c
            });
            sheet(&mut tris, SKIN, 200, 580, |u, v| {
                let a = 52.0 + v * (neck.long() - 53.0);
                let r = u * TAU - PI;
                let n = neck.out(a, r);
                let sink = 0.10 * smooth(62.0, 52.0, a);
                let mut c = corner(neck.at(a, r) - n * sink, n, Vec3::ZERO);
                c.uv = vec2(a, r);
                c
            });
            sheet(&mut tris, SKIN, 120, 260, |u, v| {
                let (a, r) = (v * 420.0, u * TAU - PI);
                let n = body.out(a, r);
                let mut c = corner(body.at(a, r) - n * 1.0, n, Vec3::ZERO);
                c.uv = vec2(300.0, r);
                c
            });
            velvet(&mut tris, &neck, eye_at, 330_000, rng);
            // The front of the chest, where the coat of the body begins.
            velvet(&mut tris, &body, Vec2::ZERO, 60_000, rng);
        }
        // Eyes: pale yellow, in a bare ring.
        let mut eye = [Vec3::ZERO; 2];
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let r = side * eye_at.y;
            let n = (neck.out(eye_at.x, r) + Vec3::Z * 0.08).normalize();
            let at = neck.at(eye_at.x, r) - n * (BALL - 1.6);
            eye[i] = at;
            eye::set(
                &mut tris,
                AnimalEye::Flamingo,
                at,
                [n, Vec3::Z],
                [BALL, 0.74 * BALL],
                |p| p,
            );
            if whole {
                let rim = |u: f32, v| foreplay_fauna::flamingo::eyelid(at, n, u * TAU, v);
                sheet(&mut tris, LID, 96, 24, |u, v| {
                    let (p, colour) = rim(u, v);
                    let along = rim(u + 0.001, v).0 - rim(u - 0.001, v).0;
                    let out = rim(u, v + 0.002).0 - rim(u, v - 0.002).0;
                    let normal = along.cross(out).normalize_or(n);
                    let mut c = corner(p, normal * normal.dot(n).signum(), colour);
                    c.uv = vec2(u, v);
                    c
                });
            }
        }
        beak(&mut tris);
        if whole {
            for side in [-1.0, 1.0] {
                foreplay_fauna::flamingo::cheek_down(&neck, near, eye_at, side, 8, |f, p, along, n, _| {
                    let line = std::array::from_fn(|k| {
                        let t = k as f32 / 3.0;
                        (p + along * (f.vane.long * t) + n * (f.rise[1] * t * (1.6 - 0.6 * t)), n)
                    });
                    velvet_lock(&mut tris, &line, 0.085, foreplay_fauna::flamingo::tint(&f, 0.5, false));
                });
            }
        }

        // Feathers of the body.
        let mut feathers = Vec::new();
        let mut put = |tris: &mut Vec<Tri>, f: Feather3, l: &Loft, rng: &mut Rng| {
            let mut f = f;
            if !matches!(f.kind, QUILL | TAIL) {
                let many = (26.0 + 0.55 * f.vane.long) as usize;
                fluff(
                    tris,
                    &f,
                    l,
                    9.0 + 0.05 * f.vane.long,
                    many,
                    |v, _| dye(&f, v),
                    rng,
                );
                f.rise[0] -= 0.4;
                f.rise[1] *= 0.55;
            }
            let rows = (f.vane.long / 5.0).clamp(6.0, 60.0) as usize;
            let mut grid = Vec::new();
            f.grid(l, 8, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                });
            });
            quilt(tris, grid, 8, rows, PLUME + feathers.len() as u16);
            feathers.push(f);
        };
        for f in dress(&body) {
            if !whole {
                break;
            }
            put(&mut tris, f, &body, rng);
        }
        // Legs. The joint that bends backwards is the ankle, not the knee.
        let (legs, ground) = stance();
        let feet = legs.map(|l| l.sole);
        let lift = |p: Vec3| ground + shore(p.x, p.z) - shore(feet[0].x, feet[0].z);
        for (i, &Leg { knee, hock, sole, .. }) in legs.iter().enumerate() {
            // Only the part below the feather cuff is visible.
            let y = at(0.0, if i == 0 { 236.0 } else { 226.0 }).y;
            let cuff = knee.lerp(hock, ((y - knee.y) / (hock.y - knee.y)).max(0.0));
            if whole {
                leg(&mut tris, cuff, hock, sole);
            }
            foot(&mut tris, sole, if i == 0 { 1.0 } else { -1.0 }, &lift);
            let end = cuff.lerp(hock, 0.30);
            let one = |t: f32, big: f32| Slice {
                at: cuff.lerp(end, t),
                up: big,
                down: big,
                wide: big,
            };
            let l = Loft::new(&[one(0.0, 30.0), one(0.55, 16.0), one(1.0, 5.6)], Vec3::Z);
            for f in coat(&l, 80 + i as u64, [0.5, l.long() - 9.0], |a, r, _| {
                Some(plume(
                    vec2(a, r),
                    THIGH,
                    vane(24.0, 4.0, 0.9),
                    [0.2, 1.6],
                    1,
                ))
            })
            .into_iter()
            .filter(|_| whole)
            {
                put(&mut tris, f, &l, rng);
            }
        }
        if !whole {
            flamingo_inside::build(&mut tris, legs, coat_ == 0);
        }
        land(&mut tris, ground, feet[0], &feet);
        println!("{} feathers besides the velvet of the neck", feathers.len());
        Self {
            tris,
            feet,
            feathers,
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            make(colour, Vec3::ZERO, rough, gloss, n)
        };
        if kind >= PLUME {
            let f = &self.feathers[usize::from(kind - PLUME)];
            let soft = !matches!(f.kind, QUILL | TAIL);
            let b = f.look(c.uv.x * if soft { 1.25 } else { 1.0 }, c.uv.y, fine)?;
            let colour = dye(f, b.u) * if soft { 0.80 } else { b.shade };
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            return make(
                colour,
                colour * 0.45,
                if soft { 0.75 } else { 0.5 },
                0.015,
                n,
            );
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            BARB => make(c.colour, c.colour * 0.55, 0.6, 0.014, c.n),
            SKIN => {
                let (a, r) = (c.uv.x, c.uv.y);
                if a > 60.0 {
                    return plain(CORAL * 0.72, 0.8, 0.01, c.n);
                }
                let g = noise(vec2(a * 1.3, r * 20.0));
                let pale = smooth(6.0, 20.0, a);
                let colour =
                    vec3(0.71, 0.60, 0.53).lerp(vec3(0.63, 0.61, 0.60), pale) * (0.95 + 0.10 * g);
                plain(colour, 0.5, 0.03, (c.n + Vec3::splat(0.10 * g)).normalize())
            }
            CHEEK => {
                let ridge = foreplay_fauna::flamingo::cheek_fold(c.uv.x, c.uv.y);
                plain(c.colour, 0.56 - 0.10 * ridge, 0.03, c.n)
            }
            LID => {
                let g = noise(vec2(c.uv.x * 12.0, c.uv.y * 1.2));
                plain(c.colour * (0.98 + 0.09 * g), 0.45, 0.03, c.n)
            }
            UPPER | LOWER => {
                // Small pores across the pale base, fine longitudinal ridges
                // and cooler reflections on the black keratin.
                let (r, s) = (c.uv.x, c.uv.y);
                let pore = noise(vec2(r * 38.0, s * 2.4));
                let ridge = (r * 120.0 + 1.2 * noise(vec2(r * 9.0, s * 0.18))).sin();
                let dark = smooth(0.16, 0.025, c.colour.x);
                let colour = c.colour * (1.0 + 0.082 * pore + 0.045 * ridge);
                let n = (c.n + vec3(pore * 0.045, ridge * 0.034, pore * 0.036)).normalize();
                let rough = foreplay_fauna::flamingo::horn_roughness(s, r, kind == LOWER, c.colour);
                plain(colour, rough, 0.038 + 0.015 * dark, n)
            }
            LEG => {
                // Broad rings in front, small nets behind; red at the ankle.
                let (u, s) = (c.uv.x * TAU, c.uv.y);
                let ring = s / 3.4 + 0.12 * noise(vec2(u * 2.0, s * 0.1));
                let cut = ring.fract();
                let seam = smooth(0.0, 0.14, cut) * smooth(1.0, 0.86, cut);
                let bead = smooth(0.05, 0.35, noise(vec2(u * 5.0, s * 0.55)).abs());
                let front = smooth(-0.2, 0.3, c.n.z);
                let h = bead + (seam - bead) * front;
                let own = hash(ring.floor(), 3.0);
                let grey = vec3(0.40, 0.215, 0.295).lerp(vec3(0.46, 0.27, 0.358), own);
                // The toes are lilac grey against their red web.
                let grey = grey.lerp(vec3(0.33, 0.25, 0.265), c.colour.y);
                let red = vec3(0.62, 0.110, 0.188);
                let colour = grey.lerp(red, c.colour.x) * (0.62 + 0.38 * h);
                let n = (c.n + vec3(0.0, (0.5 - cut) * 0.32 * front, 0.0)).normalize();
                plain(colour, 0.42, 0.038, n)
            }
            WEB => {
                // Wrinkled red skin, folds running from toe to toe.
                let q = c.uv;
                let fold = noise(vec2(q.x * 7.0 + 0.6 * noise(q * 0.09), q.y * 0.55))
                    + 0.6 * noise(vec2(q.x * 19.0, q.y * 0.9 + 0.8 * q.x));
                let dust = smooth(
                    0.35,
                    0.95,
                    noise(q * vec2(9.0, 0.35)) + 0.5 * noise(q * vec2(31.0, 1.1)),
                );
                let colour = vec3(0.60, 0.085, 0.142) * (0.88 + 0.20 * fold);
                let colour = colour.lerp(vec3(0.33, 0.27, 0.22), 0.22 * dust);
                make(
                    colour,
                    colour * 0.25,
                    0.40,
                    0.04,
                    (c.n + vec3(0.12, 0.0, 0.10) * fold).normalize(),
                )
            }
            CLAW => {
                let g = noise(vec2(c.uv.x * 14.0, c.uv.y * 0.4));
                plain(Vec3::splat(0.030 + 0.012 * g), 0.30, 0.045, c.n)
            }
            SAND => {
                let p = vec2(c.p.x, c.p.z);
                let grain = noise(p * 1.1) + 0.7 * noise(p * 2.7 + 9.0);
                let patch = noise(p * 0.011 + 4.0) * 0.5 + 0.5;
                // Dark and shining where it is wet.
                let wet = smooth(22.0, 2.0, c.uv.x + 5.0 * noise(p * 0.02));
                let dry = vec3(0.40, 0.335, 0.26).lerp(vec3(0.31, 0.255, 0.20), patch);
                let colour = dry * (0.92 + 0.16 * grain) * (1.0 - 0.50 * wet);
                let speck = smooth(0.62, 0.70, noise(p * 0.55 + 31.0))
                    * hash(p.x.div_euclid(3.0), p.y.div_euclid(3.0));
                let colour = colour.lerp(vec3(0.62, 0.56, 0.48), 0.65 * speck);
                let tilt = vec3(noise(p * 1.4), 0.0, noise(p * 1.4 + 50.0)) * (0.40 - 0.34 * wet);
                plain(
                    colour,
                    0.85 - 0.62 * wet,
                    0.02 + 0.020 * wet,
                    (c.n + tilt).normalize(),
                )
            }
            WATER => {
                let p = vec2(c.p.x, c.p.z);
                let f = |q: Vec2| {
                    noise(q * vec2(0.013, 0.0065)) + 0.35 * noise(q * vec2(0.037, 0.019) + 7.0)
                };
                let e = 6.0;
                let calm = smooth(-60.0, -900.0, p.x) * 0.75 + 0.25;
                let n = vec3(
                    (f(p - Vec2::X * e) - f(p + Vec2::X * e)) * 0.42 * calm,
                    1.0,
                    (f(p - Vec2::Y * e) - f(p + Vec2::Y * e)) * 0.42 * calm,
                );
                make(
                    vec3(0.030, 0.050, 0.040),
                    vec3(0.45, 0.44, 0.36) * smooth(-500.0, -60.0, p.x),
                    0.06,
                    0.022,
                    n.normalize(),
                )
            }
            _ => None,
        }
    }
}

/// The feathers of the neck are tiny and stand close: a velvet of barbs that
/// parts in fine wrinkles where the neck bends.
fn velvet(tris: &mut Vec<Tri>, neck: &Loft, eye: Vec2, many: usize, rng: &mut Rng) {
    // Without an eye it is the chest.
    let chest = eye == Vec2::ZERO;
    let long = if chest { 60.0 } else { neck.long() };
    let mut done = 0;
    while done < many {
        let (a, r) = (rng.next() * (long - 4.0), (rng.next() - 0.5) * TAU);
        done += 1;
        // Even over the skin, thinner where it is narrow.
        if !chest && foreplay_fauna::flamingo::cheek_cover(a, r) { continue; }
        if rng.next() * 40.0 > neck.stretch(a, r).y || !chest && bare(a, r, eye) < 0.0 && a < 45.0 {
            continue;
        }
        let near = if chest {
            1.0
        } else {
            smooth(0.0, 1.6, bare(a, r, eye)).max(smooth(38.0, 46.0, a))
        };
        // Feathers show as tufts: barbs of one lean together.
        let size = 3.2 + 6.0 * smooth(480.0, long, a);
        let run = neck.stretch(a, r);
        let cell = (vec2(a * run.x, r * run.y) / size).floor();
        let own = hash(cell.x, cell.y);
        let reach = (3.2
            + 2.6 * smooth(20.0, 90.0, a)
            + if chest {
                14.0
            } else {
                16.0 * smooth(500.0, long, a)
            })
            * (0.45 + 0.55 * near)
            * (0.7 + 0.6 * rng.next());
        let reach = reach * (0.25 + 0.75 * near);
        let turn = 0.5 * (own - 0.5) + 0.35 * (rng.next() - 0.5);
        let lift = 0.10 + 0.14 * hash(cell.y, cell.x) + 0.10 * rng.next();
        let wide = 0.085 + 0.03 * smooth(400.0, long, a);
        let wave = noise(vec2(a * 0.06, r * 2.0));
        let c = CORAL.lerp(FLAME, 0.30 + 0.25 * wave).lerp(
            PALE,
            0.22 * own
                + if chest {
                    0.0
                } else {
                    0.25 * smooth(60.0, 20.0, a)
                },
        );
        // Stronger coral is confined to the crown and upper neck.
        let head = if chest { 0.0 } else { smooth(145.0, 52.0, a) };
        let c = c.lerp(vec3(0.73, 0.085, 0.039), head * (0.80 + 0.14 * wave));
        let c = c.lerp(vec3(0.68, 0.42, 0.31), 0.65 * (1.0 - near));
        let c = c * (0.82 + 0.20 * own + 0.18 * rng.next());
        let mut q = vec2(a, r);
        let mut line = [(Vec3::ZERO, Vec3::Y); 4];
        for (k, p) in line.iter_mut().enumerate() {
            let t = k as f32 / 3.0;
            let n = neck.out(q.x, q.y);
            *p = (
                neck.at(q.x, q.y) + n * reach * lift * t * (1.6 - 0.6 * t),
                n,
            );
            q += vec2(turn.cos(), turn.sin()) * (reach / 3.0) / run;
        }
        velvet_lock(tris, &line, wide, c);
    }
}

fn velvet_lock(tris: &mut Vec<Tri>, line: &[(Vec3, Vec3); 4], wide: f32, c: Vec3) {
    for k in 0..3 {
        let at = |k: usize, x: f32| {
            let (p, n) = line[k];
            let way = line[(k + 1).min(3)].0 - line[k.saturating_sub(1)].0;
            let side = n.cross(way).normalize_or(Vec3::X);
            let t = k as f32 / 3.0;
            corner(
                p + side * x * wide * (1.0 - 0.75 * t),
                (n + side * x * 0.6).normalize(),
                c * (0.72 + 0.34 * t),
            )
        };
        for c in [
            [at(k, -1.0), at(k, 1.0), at(k + 1, -1.0)],
            [at(k, 1.0), at(k + 1, 1.0), at(k + 1, -1.0)],
        ] {
            tris.push(Tri { c, kind: BARB });
        }
    }
}

/// Bent in the middle: a thin lid of an upper half on a deep trough.
fn beak(tris: &mut Vec<Tri>) {
    let line = |all: &[(f32, f32, f32, f32, f32)]| -> Vec<Slice> {
        all.iter()
            .map(|&(x, y, up, down, wide)| Slice {
                at: near(x, y),
                up: up / 4.41 * DOT,
                down: down / 4.41 * DOT,
                wide,
            })
            .collect()
    };
    let bill = |tris: &mut Vec<Tri>, kind, line: &[Slice], back, square| {
        let mut l = Loft::new(line, back);
        l.square = square;
        let (a, b) = (near(90.0, 300.0), near(180.0, 472.0));
        let e = (b - a).normalize();
        let coat = |u: f32, v: f32| {
            let (s, r) = (v.clamp(0.0, 1.0) * l.long(), u.rem_euclid(1.0) * TAU);
            let p = l.at(s, r);
            let (depth, colour) = foreplay_fauna::flamingo::keratin(
                s, r, kind == LOWER, (p - a).dot(vec3(0.0, e.z, -e.y)),
            );
            let n = l.out(s.min(l.long() - 1.0), r);
            (p + n * depth, colour, n)
        };
        sheet(tris, kind, 124, 168, |u, v| {
            let (p, colour, hint) = coat(u, v);
            let n = bent(|x, y| coat(x, y).0, u, v);
            let mut c = corner(p, if n.dot(hint) < 0.0 { -n } else { n }, colour);
            c.uv = vec2(u * TAU, v * l.long());
            c
        });
    };
    bill(
        tris,
        UPPER,
        &line(&[
            (420.0, 208.0, 62.0, 51.0, 11.5),
            (345.0, 218.0, 58.0, 52.0, 15.6),
            (270.0, 232.0, 46.0, 40.0, 14.6),
            (200.0, 254.0, 32.0, 25.0, 13.6),
            (146.0, 284.0, 25.0, 19.0, 13.0),
            (112.0, 332.0, 21.0, 18.0, 12.2),
            (97.0, 400.0, 20.0, 18.0, 10.8),
            (85.0, 480.0, 19.0, 17.0, 8.6),
            (73.0, 560.0, 12.0, 12.0, 5.4),
            (64.0, 604.0, 2.0, 2.0, 1.4),
        ]),
        Vec3::Y,
        0.80,
    );
    bill(
        tris,
        LOWER,
        &line(&[
            (440.0, 260.0, 17.0, 19.0, 6.2),
            (380.0, 289.0, 31.0, 28.0, 13.8),
            (310.0, 306.0, 44.0, 40.0, 15.6),
            (245.0, 336.0, 74.0, 58.0, 15.0),
            (188.0, 378.0, 78.0, 56.0, 14.4),
            (150.0, 428.0, 56.0, 42.0, 12.6),
            (120.0, 486.0, 26.0, 30.0, 10.0),
            (95.0, 545.0, 14.0, 18.0, 6.6),
            (71.0, 596.0, 3.0, 4.0, 2.0),
        ]),
        Vec3::Y,
        0.84,
    );
}

fn leg(tris: &mut Vec<Tri>, cuff: Vec3, hock: Vec3, sole: Vec3) {
    let from = tris.len();
    let top = cuff.lerp(hock, 0.12);
    tube(
        tris,
        LEG,
        &[
            top,
            cuff.lerp(hock, 0.5) + Vec3::Z * 1.0,
            hock + (cuff - hock).normalize() * 24.0,
            hock,
            hock + (sole - hock).normalize() * 24.0,
            hock.lerp(sole, 0.5) + Vec3::Z * 1.5,
            sole + Vec3::Y * 16.0,
            sole + Vec3::Y * 1.0,
        ],
        |t| {
            // Seven even pieces along `t`.
            let knob = (-((t - 3.0 / 7.0).abs() / 0.105).powf(2.6)).exp();
            6.0 + 2.6 * smooth(0.30, 0.0, t) + 4.6 * knob + 2.2 * smooth(0.90, 1.0, t)
        },
        48,
        900,
    );
    for t in &mut tris[from..] {
        for c in &mut t.c {
            let ankle = smooth(58.0, 12.0, (c.p.y - hock.y).abs());
            let low = smooth(44.0, 8.0, c.p.y - sole.y);
            c.colour = Vec3::X * (ankle * 0.85).max(low * 0.8);
        }
    }
}

/// Three toes in front with a web between them, and a small one behind.
fn foot(tris: &mut Vec<Tri>, sole: Vec3, side: f32, ground: &dyn Fn(Vec3) -> f32) {
    // Angle from ahead, length and thickness of each toe.
    let toes = [
        (-0.62 * side, 66.0f32, 5.0f32),
        (-0.02 * side, 88.0, 5.4),
        (0.58 * side, 80.0, 5.0),
    ];
    let on = |a: f32, l: f32, h: f32| {
        let p = sole + vec3(a.sin(), 0.0, a.cos()) * l;
        vec3(p.x, ground(p) + h, p.z)
    };
    // Toes bow a little outwards.
    let bow = |a: f32, t: f32| a * (1.0 + 0.16 * (t * PI).sin());
    for (a, long, fat) in toes {
        let way: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                // Low arches between the joints.
                on(
                    bow(a, t),
                    2.0 + t * long,
                    fat * (1.1 - 0.35 * t)
                        + 5.0 * (1.0 - t).powi(3)
                        + 1.1 * (t * 3.0 * PI).sin().abs(),
                )
            })
            .collect();
        let from = tris.len();
        tube(
            tris,
            LEG,
            &way,
            |t| fat * (1.05 - 0.50 * t) * (1.0 + 0.07 * (t * 3.0 * TAU).cos()),
            36,
            260,
        );
        for t in &mut tris[from..] {
            for c in &mut t.c {
                let far = vec2(c.p.x - sole.x, c.p.z - sole.z).length() / long;
                c.colour = vec3(0.75 * smooth(0.45, 0.0, far) + 0.05, 1.0, 0.0);
            }
        }
        let claw: Vec<Vec3> = (0..=5)
            .map(|i| {
                let t = i as f32 / 5.0;
                on(bow(a, 1.0), long - 1.5 + 9.5 * t, 3.6 - 2.6 * t * t)
            })
            .collect();
        tube(
            tris,
            CLAW,
            &claw,
            |t| 2.7 * (1.0 - t * t * 0.9).max(0.0).sqrt(),
            20,
            40,
        );
    }
    for w in 0..2 {
        let (l, r) = (toes[w], toes[w + 1]);
        let web = |u: f32, v: f32| {
            let a = bow(l.0, v) + (bow(r.0, v) - bow(l.0, v)) * u;
            // Its edge hangs in a bow between the claws.
            let reach = (l.1 + (r.1 - l.1) * u) * (0.97 - 0.24 * (u * PI).sin());
            let ripple = 0.8 * noise(vec2(u * 9.0, v * 5.0 + w as f32 * 9.0))
                + 0.5 * noise(vec2(u * 23.0, v * 9.0));
            let h =
                2.6 + 3.0 * (1.0 - v).powi(2) + ripple * smooth(0.0, 0.2, v) - 1.2 * (u * PI).sin();
            on(a, 3.0 + v * reach, h)
        };
        sheet(tris, WEB, 90, 110, |u, v| {
            let n = bent(web, u, v);
            let mut c = corner(web(u, v), if n.y < 0.0 { -n } else { n }, Vec3::ZERO);
            c.uv = vec2(u + 3.0 * w as f32, v * 80.0);
            c
        });
    }
    // The hind toe hardly reaches the ground.
    let hind = [
        sole + vec3(0.0, 12.0, -5.0),
        sole + vec3(-1.0, 9.0, -13.0),
        sole + vec3(-2.0, 4.5, -19.0),
    ];
    let from = tris.len();
    tube(tris, LEG, &hind, |t| 3.6 - 1.4 * t, 20, 60);
    for t in &mut tris[from..] {
        for c in &mut t.c {
            c.colour = Vec3::X * 0.4;
        }
    }
    tube(
        tris,
        CLAW,
        &[
            hind[2] + Vec3::Z,
            hind[2] + vec3(0.0, -1.5, -4.0),
            hind[2] + vec3(0.0, -3.4, -6.5),
        ],
        |t| 2.2 * (1.0 - t).sqrt(),
        14,
        20,
    );
}

/// Wet sand, and the lagoon behind.
fn land(tris: &mut Vec<Tri>, ground: f32, foot: Vec3, feet: &[Vec3; 2]) {
    let zero = shore(foot.x, foot.z);
    let water = ground - zero;
    let height = |x: f32, z: f32| {
        // Pressed in under the feet, with a low rim.
        let press: f32 = feet
            .iter()
            .map(|f| {
                let d = vec2(x - f.x, z - f.z - 34.0).length();
                -2.2 * smooth(70.0, 40.0, d) + 1.6 * smooth(40.0, 72.0, d) * smooth(110.0, 76.0, d)
            })
            .sum();
        shore(x, z) + press
    };
    // Fine near the feet, coarse far away.
    let far = |u: f32, size: f32| {
        let t = u * 2.0 - 1.0;
        t.signum() * (size * 0.10 * t.abs() + size * 0.90 * t.abs().powi(4))
    };
    sheet(tris, SAND, 900, 900, |u, v| {
        let (x, z) = (300.0 + far(u, 3200.0), far(v, 3200.0));
        let e = 1.5;
        let n = vec3(
            height(x - e, z) - height(x + e, z),
            2.0 * e,
            height(x, z - e) - height(x, z + e),
        );
        let mut c = corner(vec3(x, water + height(x, z), z), n.normalize(), Vec3::ZERO);
        c.uv = vec2(height(x, z), 0.0);
        c
    });
    sheet(tris, WATER, 1, 1, |u, v| {
        corner(
            vec3(200.0 - 60_000.0 * u, water, (v - 0.5) * 80_000.0),
            Vec3::Y,
            Vec3::ZERO,
        )
    });
}
