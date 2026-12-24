//! A male ruby-throated hummingbird, hovering at a cardinal flower. It looks
//! along +z, its left is +x. Shape and colours are measured from photographs in
//! the public domain (iNaturalist, CC0). Counts and courses of the feathers
//! follow Clark 1906 and Wetmore 1936, the mirrors of the throat Giraldo 2018.

use crate::down::{self, BARB};
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{hash, noise, quilt, tube};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{PLAIN, bent, corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{AnimalEye, EyeRecipe, IrisMaps};
pub use foreplay_fauna::hummingbird::*;
use foreplay_fauna::{Feather3, Loft, Slice, coat};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const SKIN: u16 = 9;
const BILL: u16 = 2;
const EYE: u16 = 3;
const FOOT: u16 = 5;
const TONGUE: u16 = 6;
const PETAL: u16 = 7;
const STEM: u16 = 8;
const PLUME: u16 = 64;

pub struct Hummingbird {
    pub tris: Vec<Tri>,
    feathers: Vec<Feather3>,
    iris: IrisMaps,
    eye: [Vec3; 2],
    gaze: [Vec3; 2],
}

pub fn pipe(tris: &mut Vec<Tri>, kind: u16, way: &[Vec3], size: impl Fn(f32) -> f32, n: usize) {
    let way: Vec<Vec3> = way.iter().map(|p| *p * MM).collect();
    tube(tris, kind, &way, |t| size(t) * MM, 20, n);
}

impl Hummingbird {
    /// `coat` is 2 with all its feathers, 1 down to the muscles, 0 opened.
    pub fn new(rng: &mut Rng, coat_: u8) -> Self {
        let whole = coat_ == 2;
        let body = trunk();
        let mut tris = Vec::new();
        let mut feathers = Vec::new();
        let put = |tris: &mut Vec<Tri>, feathers: &mut Vec<Feather3>, f: Feather3, l: &Loft| {
            let rows = (f.vane.long / 2.5).clamp(6.0, 60.0) as usize;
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
        for f in dress(&body).into_iter().filter(|f| whole || f.kind == TAIL) {
            let mut f = f;
            if f.kind == BODY && f.vane.loose > 0.45 {
                fluff(&mut tris, &f, &body, rng);
                f.rise[0] -= 0.03 * MM;
                f.rise[1] *= 0.55;
            }
            put(&mut tris, &mut feathers, f, &body);
        }
        let on_body = feathers.len();
        // The skin under it all.
        if whole {
            sheet(&mut tris, SKIN, 160, 260, |u, v| {
                let (a, r) = (v * 60.0 * MM, u * TAU - PI);
                let n = body.out(a, r);
                let hole = smooth(2.2, 1.3, eyed(a / MM, r));
                let mut c = corner(body.at(a, r) - n * (0.10 + 0.75 * hole) * MM, n, Vec3::ZERO);
                c.uv = vec2(a, r);
                c
            });
        }
        let (mut eye, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let (a, r) = (EYE_AT.x * MM, side * EYE_AT.y);
            let n = (body.out(a, r) + Vec3::Z * 0.10).normalize();
            let at = body.at(a, r) - n * (BALL - 0.42 * MM);
            (eye[i], gaze[i]) = (at, n);
            sheet(&mut tris, EYE + i as u16, 80, 60, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, Vec3::ZERO)
            });
            // Lids: a thin dark rim, a little flat above.
            let x = n.cross(Vec3::Y).normalize();
            let y = x.cross(n) * -1.0;
            let y = if y.y < 0.0 { -y } else { y };
            for (big, fat) in [(1.30, 0.13), (1.50, 0.17)] {
                let way: Vec<Vec3> = (0..=32)
                    .map(|j| {
                        let t = j as f32 / 32.0 * TAU;
                        let q = vec2(t.cos(), t.sin() * if t.sin() > 0.0 { 0.86 } else { 0.95 });
                        let b = big * MM * q.length();
                        at + (x * q.x + y * q.y) * big * MM
                            + n * ((BALL * BALL - b * b).max(0.0).sqrt() + 0.02 * MM)
                    })
                    .collect();
                tube(&mut tris, SKIN, &way, |_| fat * MM, 10, 120);
            }
        }
        // The bill: two half pipes, the upper over the lower, bent a trace.
        let along = |t: f32, y: f32| vec3(0.0, y - 0.55 * t * t, -2.0 + 18.5 * t);
        for (y, up, down, wide, long) in [
            (0.10f32, 0.62f32, 0.20f32, 0.66f32, 1.0f32),
            (-0.18, 0.18, 0.50, 0.58, 0.985),
        ] {
            let line: Vec<Slice> = (0..=9)
                .map(|i| {
                    let t = i as f32 / 9.0;
                    let k = 0.30 + 0.70 * (1.0 - t).powf(1.7) + 0.42 * smooth(0.25, 0.0, t);
                    let k = k * smooth(1.04, 0.88, t).max(0.10);
                    Slice {
                        at: along(t * long, y * (1.0 - 0.72 * t)) * MM,
                        up: up * k * MM,
                        down: down * k * MM,
                        wide: wide * k * MM,
                    }
                })
                .collect();
            let l = Loft::new(&line, Vec3::Y);
            let long = l.long();
            sheet(&mut tris, BILL, 48, 160, |u, v| {
                let (a, r) = (v * long, u * TAU);
                let mut c = corner(l.at(a, r), l.out(a.clamp(1.5, long - 1.5), r), Vec3::ZERO);
                c.uv = vec2(r, a);
                c
            });
        }
        // The tongue, forked at its end.
        let tip = along(1.0, 0.0);
        for side in [1.0f32, -1.0] {
            let way = [
                tip - Vec3::Z * 1.5,
                tip + vec3(0.02 * side, -0.02, 1.5),
                tip + vec3(0.06 * side, -0.10, 3.0),
                tip + vec3(0.22 * side, -0.25, 4.6),
            ];
            pipe(&mut tris, TONGUE, &way, |t| 0.085 * (1.0 - 0.6 * t), 40);
        }
        // Wings, up and back at the start of the downstroke.
        let laid = quills();
        let wings = [
            Wing::new(1.0, vec3(0.70, 0.62, -0.42), vec3(0.0, 0.45, 0.9)),
            Wing::new(-1.0, vec3(-0.62, 0.72, -0.36), vec3(0.0, 0.45, 0.9)),
        ];
        for (w, wing) in wings.iter().enumerate() {
            for l in laid.iter().filter(|l| whole || l.feather.kind == QUILL) {
                let rows = (l.feather.vane.long / 2.5).clamp(7.0, 70.0) as usize;
                let grid = l
                    .grid(wing, 8, rows)
                    .into_iter()
                    .map(|(p, uv)| Corner {
                        p,
                        n: Vec3::ZERO,
                        colour: Vec3::ZERO,
                        uv,
                    })
                    .collect();
                quilt(&mut tris, grid, 8, rows, PLUME + feathers.len() as u16);
                let mut f = l.feather.clone();
                f.seed ^= (w as u64) << 30;
                feathers.push(f);
            }
            if !whole {
                continue;
            }
            // Arm and hand, in scales that run back over the front edge.
            let spot = |x: f32, thick: f32| Slice {
                at: wing.at(x, Wing::front(x) + 0.2, 0.0),
                up: thick * MM,
                down: thick * MM,
                wide: 0.95 * thick.max(0.5) * MM,
            };
            let arm = Loft::new(
                &[
                    spot(-2.5, 2.4),
                    spot(0.5, 1.7),
                    spot(4.0, 1.05),
                    spot(WRIST, 0.85),
                    spot(12.0, 0.62),
                    spot(TIP, 0.42),
                    spot(TIP + 2.5, 0.20),
                ],
                wing.up,
            );
            let long = arm.long();
            sheet(&mut tris, SKIN, 40, 120, |u, v| {
                let (a, r) = (v * long, u * TAU - PI);
                let mut c = corner(
                    arm.at(a, r) - arm.out(a, r) * 0.2,
                    arm.out(a, r),
                    Vec3::ZERO,
                );
                c.uv = vec2(500.0, r);
                c
            });
            // Which side of the arm looks forward.
            let ahead = if arm
                .at(long * 0.5, FRAC_PI_2)
                .distance(wing.at(9.0, -9.0, 0.0))
                < arm
                    .at(long * 0.5, -FRAC_PI_2)
                    .distance(wing.at(9.0, -9.0, 0.0))
            {
                1.0
            } else {
                -1.0
            };
            let scales = coat(&arm, 70 + w as u64, [1.0, long - 2.0], |a, r, _| {
                let t = a / long;
                let big = 2.1 - 1.2 * t;
                let mut f = vane(big, big * 0.36, 0.35);
                f.pitch = 0.5;
                let mut one = plume(vec2(a, r), ARM, f, [0.03, 0.14]);
                // Away from the front edge, over the top and under alike.
                let off = r * ahead - FRAC_PI_2;
                let off = off.sin().atan2(off.cos());
                one.aim = ahead * (off * 1.6).clamp(-1.15, 1.15);
                if off < 0.0 && off > -PI {
                    // The upper side.
                } else {
                    one.kind = LINING;
                }
                Some(one)
            });
            for f in scales {
                put(&mut tris, &mut feathers, f, &arm);
            }
            let _ = wing.side;
        }
        feet(&mut tris, &body);
        if !whole {
            let heels = [1.0, -1.0].map(|s| {
                let l = thigh(&body, s);
                l.at(l.long(), 0.0) / MM - Vec3::Z * 0.5
            });
            inside::build(&mut tris, &wings, heels, coat_ == 0);
        }
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate().filter(|_| whole) {
            // Puffs of down over the shanks.
            let l = thigh(&body, side);
            for f in coat(&l, 90 + i as u64, [0.5, l.long() - 3.0], |a, r, _| {
                Some(plume(vec2(a, r), SHANK, vane(2.6, 0.75, 1.0), [0.03, 0.25]))
            }) {
                fluff(&mut tris, &f, &l, rng);
                put(&mut tris, &mut feathers, f, &l);
            }
        }
        flower(&mut tris, rng);
        println!("{on_body} feathers on the body, {} in all", feathers.len());
        let iris = IrisMaps::grow(
            &EyeRecipe::animal(AnimalEye::Hummingbird, 3).iris,
            1024,
            128,
        );
        Self {
            tris,
            feathers,
            iris,
            eye,
            gaze,
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through: Vec3::ZERO,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        if kind >= PLUME {
            let f = &self.feathers[usize::from(kind - PLUME)];
            let soft = f.vane.loose > 0.45 && matches!(f.kind, BODY | SHANK);
            // Soft ones are strands; under them lies only their shadowed web.
            let b = f.look(c.uv.x * if soft { 1.25 } else { 1.0 }, c.uv.y, fine)?;
            let (colour, film) = dye(f, b.u, b.v);
            let (colour, film) = if soft {
                (colour * 0.72, 0.0)
            } else {
                (colour, film)
            };
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let big = matches!(f.kind, QUILL | TAIL);
            let film = if b.shaft > 0.0 { 0.0 } else { film };
            // The mirrors stand like blinds, tilted a fifth of a right angle.
            let own = hash(f.seed as f32 * 0.71 % 89.0, 2.0) - 0.5;
            let red = film > 640.0;
            let lean = if film > 0.0 {
                vec2(0.10 * own, if red { 0.18 * own + 0.36 } else { 0.55 * own })
            } else {
                Vec2::ZERO
            } + b.lean;
            let n = (c.n + c.colour * lean.x + along * lean.y).normalize();
            let quill = if big {
                vec3(0.030, 0.022, 0.018)
            } else {
                colour
            };
            let colour = colour.lerp(quill, b.shaft) * b.shade;
            let colour = if big {
                colour
            } else {
                colour.lerp(
                    Vec3::splat(0.055),
                    smooth(f.vane.down, 0.4 * f.vane.down, b.u) * 0.8,
                )
            };
            return Some(Matter {
                colour,
                through: if b.shaft > 0.0 {
                    Vec3::ZERO
                } else if big {
                    colour * vec3(2.5, 2.1, 1.7)
                } else {
                    colour * 0.35
                },
                rough: match (big, film > 0.0) {
                    (true, _) => 0.42,
                    (_, true) => {
                        if red {
                            0.52
                        } else {
                            0.50
                        }
                    }
                    _ => 0.75,
                },
                gloss: if big { 0.04 } else { 0.012 },
                n,
                film: vec2(
                    film,
                    if film == 0.0 || big {
                        0.0
                    } else if red {
                        0.70
                    } else {
                        0.26
                    },
                ),
            });
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            BARB => Some(Matter {
                colour: c.colour,
                through: c.colour * 0.45,
                rough: 0.6,
                gloss: 0.015,
                n: c.n,
                film: Vec2::ZERO,
            }),
            SKIN => {
                let under = c.uv.x > MM && throat(c.uv.x / MM, c.uv.y) < 0.0;
                let colour = if under {
                    vec3(0.13, 0.008, 0.018)
                } else {
                    vec3(0.020, 0.016, 0.015)
                };
                plain(colour, 0.7, 0.02, c.n)
            }
            BILL => {
                // Horn, with fine scratches along it.
                let g = noise(vec2(c.uv.x * 9.0, c.uv.y * 0.12)) * 0.10;
                let n = (c.n + vec3(g, g * 0.5, 0.0)).normalize();
                plain(Vec3::splat(0.016), 0.34, 0.045, n)
            }
            TONGUE => Some(Matter {
                colour: vec3(0.42, 0.36, 0.33),
                through: vec3(0.35, 0.28, 0.25),
                rough: 0.2,
                gloss: 0.04,
                n: c.n,
                film: Vec2::ZERO,
            }),
            FOOT => {
                let ring = (c.uv.y / (0.42 * MM)).fract();
                let seam = smooth(0.0, 0.18, ring) * smooth(1.0, 0.82, ring);
                plain(
                    vec3(0.030, 0.025, 0.024) * (0.35 + 0.9 * seam),
                    0.5,
                    0.04,
                    c.n,
                )
            }
            PETAL => {
                let line = noise(vec2(c.uv.x * 26.0, c.uv.y * 2.0)) * 0.5 + 0.5;
                let cells = noise(c.uv * vec2(90.0, 120.0));
                let colour = c.colour * (0.80 + 0.28 * line) * (1.0 + 0.10 * cells);
                Some(Matter {
                    colour,
                    through: colour * vec3(0.85, 0.35, 0.3),
                    rough: 0.62,
                    gloss: 0.022,
                    n: (c.n + Vec3::splat(cells * 0.09)).normalize(),
                    film: Vec2::ZERO,
                })
            }
            STEM => {
                let g = noise(c.uv * vec2(24.0, 0.25));
                plain(c.colour * (0.9 + 0.2 * g), 0.55, 0.035, c.n)
            }
            _ if kind == EYE || kind == EYE + 1 => {
                let i = usize::from(kind - EYE);
                let d = (c.p - self.eye[i]) / BALL;
                let (n, x) = (self.gaze[i], self.gaze[i].cross(Vec3::Y).normalize());
                let q = vec2(d.dot(x), d.dot(x.cross(n)));
                let rho = q.length() / 0.72;
                let pupil = 0.55;
                let colour = if rho < pupil || rho > 1.0 || d.dot(n) < 0.0 {
                    Vec3::splat(0.002)
                } else {
                    let s = self
                        .iris
                        .sample((rho - pupil) / (1.0 - pupil), q.y.atan2(q.x));
                    s.albedo * 0.35 * (0.5 + 0.5 * s.shade.clamp(0.0, 1.0)) * smooth(1.0, 0.85, rho)
                };
                plain(colour, 0.13, 0.05, d)
            }
            _ => {
                debug_assert!(kind <= PLAIN + 1);
                plain(c.colour, 0.6, 0.04, c.n)
            }
        }
    }
}

fn fluff(tris: &mut Vec<Tri>, f: &Feather3, body: &Loft, rng: &mut Rng) {
    let many = (30.0 + f.vane.long * 1.6) as usize;
    let colour = |v: f32, side: f32| {
        let (c, film) = dye(f, v, 0.5 * side);
        // Too fine to carry mirrors: a green cast is enough.
        if film > 0.0 {
            c.lerp(vec3(0.035, 0.085, 0.022), 0.75)
        } else {
            c
        }
    };
    down::fluff(tris, f, body, MM, many, colour, rng);
}

fn thigh(body: &Loft, side: f32) -> Loft {
    let r = side * 2.55;
    let hip = body.at(44.0 * MM, r) - body.out(44.0 * MM, r) * 1.2 * MM;
    let heel = hip + vec3(0.1 * side, -2.6, 1.6) * MM;
    let one = |t: f32, big: f32| Slice {
        at: hip.lerp(heel, t),
        up: big * MM,
        down: big * MM,
        wide: big * MM,
    };
    Loft::new(&[one(0.0, 1.5), one(0.5, 1.15), one(1.0, 0.5)], Vec3::Z)
}

/// Tiny feet, tucked under the belly: three toes ahead and one behind, shut.
fn feet(tris: &mut Vec<Tri>, body: &Loft) {
    for side in [1.0f32, -1.0] {
        let l = thigh(body, side);
        let heel = l.at(l.long(), 0.0) / MM - vec3(0.0, 0.0, 0.5);
        let sole = heel + vec3(0.15 * side, -1.5, 1.9);
        pipe(
            tris,
            FOOT,
            &[heel + vec3(0.0, 0.9, -0.4), heel, sole],
            |_| 0.27,
            50,
        );
        for (spread, ahead, long) in [
            (-0.55, 1.0, 1.9),
            (0.0, 1.0, 2.2),
            (0.55, 1.0, 1.9),
            (0.1, -1.0, 1.6),
        ] {
            // A curled toe is a piece of a ring, and its claw closes it.
            let ring = 0.95;
            let bow = |t: f32, r: f32| {
                let a = 0.2 + t * 1.75;
                sole + vec3(
                    spread * (0.25 + 0.6 * a.sin()),
                    (a.cos() - 1.0) * r,
                    a.sin() * r * ahead,
                )
            };
            let toe: Vec<Vec3> = (0..=6)
                .map(|i| bow(i as f32 / 6.0 * long / 2.4, ring))
                .collect();
            pipe(
                tris,
                FOOT,
                &toe,
                |t| 0.24 - 0.05 * t + 0.02 * (t * 3.0 * TAU).cos(),
                50,
            );
            let claw: Vec<Vec3> = (0..=5)
                .map(|i| bow(long / 2.4 + i as f32 / 5.0 * 0.55, ring + 0.05))
                .collect();
            pipe(tris, FOOT, &claw, |t| 0.17 * (1.0 - t).powf(0.8) + 0.01, 24);
        }
    }
}

/// A spike of cardinal flower: tubes split along the back, three lobes hang,
/// two stand, and the joined stamens arch over with a grey beard.
fn flower(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let red = vec3(0.50, 0.009, 0.016);
    let green = vec3(0.075, 0.125, 0.028);
    // The mouth of one tube is right before the bill.
    let mouth = vec3(0.0, -1.0, 25.0);
    let axis = mouth + vec3(-3.0, 1.0, 25.0);
    let stem = |y: f32| axis + vec3(0.0012 * y * y, y, 0.0009 * y * y);
    let way: Vec<Vec3> = (0..=20).map(|i| stem(-95.0 + 8.5 * i as f32)).collect();
    let from = tris.len();
    pipe(tris, STEM, &way, |t| 2.1 - 1.1 * t, 400);
    for t in &mut tris[from..] {
        for c in &mut t.c {
            c.colour = green;
        }
    }
    for i in 0..30 {
        let first = i == 0;
        let y = if first { -5.0 } else { -84.0 + 4.7 * i as f32 };
        let turn = if first {
            PI + 0.12
        } else {
            i as f32 * 2.399 + 0.4
        };
        let foot = stem(y);
        // Round the stem; at half a turn it looks at the bird.
        let out = vec3(turn.sin(), 0.0, turn.cos());
        if !first
            && (turn - PI).rem_euclid(TAU).min((PI - turn).rem_euclid(TAU)) < 1.25
            && (y + 5.0).abs() < 13.0
        {
            continue;
        }
        let young = smooth(20.0, 52.0, y);
        let j = |rng: &mut Rng, s: f32| (rng.next() - 0.5) * s;
        let lift = 0.45 + j(rng, 0.25) + 0.5 * young;
        let end = if first {
            mouth
        } else {
            foot + (out + Vec3::Y * lift).normalize() * (24.0 - 9.0 * young)
                + vec3(j(rng, 3.0), 0.0, j(rng, 3.0))
        };
        let run = end - foot;
        let ahead = (run.normalize() - Vec3::Y * 0.15).normalize();
        let side = ahead.cross(Vec3::Y).normalize();
        let up = side.cross(ahead);
        // Calyx: a green cup with five narrow teeth.
        let base = foot.lerp(end, 0.24) + Vec3::Y * 0.5;
        let from = tris.len();
        pipe(
            tris,
            STEM,
            &[foot, foot.lerp(base, 0.5) - Vec3::Y * 0.6, base],
            |t| 0.55 + 1.35 * smooth(0.45, 0.9, t),
            40,
        );
        for k in 0..5 {
            let a = k as f32 / 5.0 * TAU + 0.3;
            let o = side * a.cos() + up * a.sin();
            pipe(
                tris,
                STEM,
                &[
                    base + o * 1.5,
                    base + o * 2.3 + ahead * 3.5,
                    base + o * 3.4 + ahead * 7.5,
                ],
                |t| 0.42 * (1.0 - t) + 0.03,
                24,
            );
        }
        for t in &mut tris[from..] {
            for c in &mut t.c {
                c.colour = green * vec3(1.0 + 0.5 * young, 1.0, 1.0);
            }
        }
        let tint = red * (0.85 + 0.3 * rng.next());
        pipe(
            tris,
            PETAL,
            &[base - ahead, base.lerp(end, 0.5), end + ahead * 0.5],
            |t| 1.35 + 0.55 * t,
            50,
        );
        let from = tris.len() - 2 * 20 * 50;
        for t in &mut tris[from..] {
            for c in &mut t.c {
                c.colour = tint;
            }
        }
        // Lobes: three broad ones hang down, two narrow ones stand aside.
        for (k, (a, wide, long)) in [
            (-0.75f32, 2.9f32, 14.0f32),
            (0.0, 3.1, 15.0),
            (0.75, 2.9, 14.0),
            (2.15, 1.1, 12.5),
            (-2.15, 1.1, 12.5),
        ]
        .into_iter()
        .enumerate()
        {
            let size = (1.0 - 0.55 * young) * (0.92 + 0.16 * rng.next());
            let o = side * a.sin() - up * a.cos();
            let across = ahead.cross(o).normalize();
            let curl = if k < 3 { 0.95 } else { 0.55 } + j(rng, 0.35) - 0.7 * young;
            let sway = j(rng, 0.25);
            let at = |u: f32, v: f32| {
                let x = u * 2.0 - 1.0;
                let shape = (0.42 + 0.58 * smooth(0.05, 0.55, v))
                    * (1.0 - smooth(0.50, 1.0, v).powf(1.6)).max(0.0).powf(0.85);
                let bend = curl * v;
                let l = long * size * v;
                let fold = 0.5 * x * x + 0.16 * (x * 7.0).cos() * smooth(0.1, 0.4, v);
                end + o * (1.5 + l * bend.sin().max(0.02) * 0.95)
                    + ahead * (l * bend.cos() + fold * 1.1)
                    + across * (x * wide * size * shape + sway * l)
                    - Vec3::Y * (0.008 * l * l)
            };
            sheet(tris, PETAL, 18, 34, |u, v| {
                let n = bent(at, u, v);
                let mut c = corner(at(u, v) * MM, n, tint * (0.88 + 0.2 * v));
                c.uv = vec2(u + k as f32 * 3.0, v + i as f32);
                c
            });
        }
        // The column: red, arched, with a grey tip and a white tuft.
        if young < 0.6 {
            let top = end + up * 8.0 + ahead * 11.0;
            let bow = [
                end + up * 0.9 - ahead * 2.0,
                end + up * 5.0 + ahead * 5.0,
                top,
                top + ahead * 2.0 - up * 1.6,
            ];
            let from = tris.len();
            pipe(tris, PETAL, &bow[..3], |_| 0.55, 40);
            for t in &mut tris[from..] {
                for c in &mut t.c {
                    c.colour = tint * 0.9;
                }
            }
            let from = tris.len();
            pipe(
                tris,
                PETAL,
                &[
                    bow[2] - ahead * 0.6 - up * 0.3,
                    bow[2].lerp(bow[3], 0.5) + up * 0.3,
                    bow[3],
                ],
                |t| 0.85 - 0.25 * t,
                24,
            );
            for t in &mut tris[from..] {
                for c in &mut t.c {
                    c.colour = vec3(0.20, 0.19, 0.22);
                }
            }
            for _ in 0..40 {
                let d = (ahead + vec3(j(rng, 1.3), j(rng, 1.3) - 0.4, j(rng, 1.3))).normalize();
                crate::hair(
                    tris,
                    bow[3] * MM,
                    d * 1.3 * MM,
                    Vec3::ZERO,
                    0.045 * MM,
                    [vec3(0.8, 0.8, 0.78); 2],
                    rng,
                );
            }
        }
    }
}
