//! An American crow on an old branch in the mist, in millimetres. It looks
//! along +z, its left is +x. Bill, crown and throat are measured from
//! photographs in the public domain (iNaturalist, CC0).

use crate::down::{BARB, fluff};
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{noise, quilt, tube, wood};
use crate::owl::moss;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::crow::*;
use foreplay_fauna::toucan::trail;
use foreplay_fauna::{Feather3, Loft};
use std::f32::consts::{PI, TAU};

/// `hair` gives its strands this kind.
const MOSS: u16 = 1;
const SKIN: u16 = 2;
const UPPER: u16 = 3;
const LOWER: u16 = 4;
const EYE: u16 = 5;
const LEG: u16 = 6;
const CLAW: u16 = 7;
const BARK: u16 = 8;
const LID: u16 = 9;
const PLUME: u16 = 64;

pub struct Crow {
    pub tris: Vec<Tri>,
    feathers: Vec<Feather3>,
    gaze: [Vec3; 2],
    eye: [Vec3; 2],
}

fn bill(tris: &mut Vec<Tri>) {
    for kind in [UPPER, LOWER] {
        let at = |u: f32, v: f32| beak(kind == UPPER, u, v);
        sheet(tris, kind, 220, 420, |u, v| {
            let e = 0.004;
            let mut n = (at((u + e).min(1.0), v) - at((u - e).max(0.0), v))
                .cross(at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0)))
                .normalize_or(Vec3::Z);
            let p = at(u, v);
            let mid = vec3(0.0, trail(&MOUTH, v).y, p.z);
            if n.dot(p - mid) < 0.0 {
                n = -n;
            }
            let mut c = corner(p, n, p);
            c.uv = vec2(1.0 - (2.0 * u - 1.0).abs(), v);
            c
        });
    }
}

/// Shank and toes: three ahead and one behind, closed round a branch.
fn foot(tris: &mut Vec<Tri>, side: f32, [bar, run, fore]: [Vec3; 3], thick: f32) -> [Vec3; 2] {
    let spot = bar + run * side * 24.0;
    let sole = spot + Vec3::Y * (thick + 4.5);
    let hock = HOCK * vec3(side, 1.0, 1.0);
    tube(
        tris,
        LEG,
        &[
            hock + vec3(0.0, 9.0, 3.0),
            hock,
            hock.lerp(sole, 0.5) - fore * 1.0,
            sole,
        ],
        |t| 3.1 + 0.9 * smooth(0.45, 0.25, t) * smooth(0.1, 0.25, t) + 0.7 * smooth(0.9, 1.0, t),
        30,
        140,
    );
    for (x, ahead, long, fat) in [
        (0.0, 1.0f32, 1.62, 1.0),
        (-9.0, 1.0, 1.28, 0.92),
        (9.0, 1.0, 1.22, 0.92),
        (1.0, -1.0, 1.10, 1.15),
    ] {
        let on = |a: f32, r: f32, wide: f32| {
            let a = a * ahead;
            spot + run * (x * side * wide) + Vec3::Y * (a.cos() * r) + fore * (a.sin() * r)
        };
        let r = thick + 3.2;
        let way: Vec<Vec3> = (0..=10)
            .map(|i| {
                let t = i as f32 / 10.0;
                on(
                    t * long,
                    r + 1.5 * (t * 3.0 * PI).sin().abs(),
                    0.15 + 1.25 * t,
                )
            })
            .collect();
        tube(
            tris,
            LEG,
            &way,
            |t| (3.3 - 0.8 * t + 0.35 * (t * 3.0 * TAU).cos()) * fat,
            26,
            110,
        );
        let nail: Vec<Vec3> = (0..=6)
            .map(|i| {
                let t = i as f32 / 6.0;
                on(
                    long - 0.07 + t * 0.72,
                    r + 0.8 + 4.2 * (t * PI).sin() - 3.2 * t * t,
                    1.40,
                )
            })
            .collect();
        tube(
            tris,
            CLAW,
            &nail,
            |t| (2.2 * (1.0 - t).powf(0.75) + 0.08) * fat,
            18,
            50,
        );
    }
    [hock, sole]
}

impl Crow {
    /// On its branch. `coat_`: 2 whole, 1 its muscles, 0 opened.
    pub fn new(coat_: u8, rng: &mut Rng) -> Self {
        let whole = coat_ == 2;
        let body = trunk(false);
        let mut tris = Vec::new();
        bill(&mut tris);
        if whole {
            sheet(&mut tris, SKIN, 300, 600, |u, v| {
                let r = u * TAU - PI;
                let a = v * v.sqrt() * 330.0;
                let p = body.at(a, r);
                let n = body.out(a.max(1.6), r);
                let d = vec2(p.y - 9.6, p.z + 15.6).length();
                let sink = 2.6 * smooth(6.4, 4.6, d) * smooth(60.0, 40.0, a);
                corner(p - n * sink, n, p)
            });
        }
        let (mut balls, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        let (at, n) = eye(&body);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let flip = vec3(side, 1.0, 1.0);
            let (at, n) = (at * flip, n * flip);
            (balls[i], gaze[i]) = (at, n);
            sheet(&mut tris, EYE + i as u16 * 32, 80, 60, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, Vec3::ZERO)
            });
            let x = n.cross(Vec3::Y).normalize();
            let y = x.cross(n);
            // The rim of the lids, set with small pale beads.
            for (big, fat, beads) in [(OPEN - 0.5, 0.32, 0.0f32), (OPEN, 0.40, 0.25)] {
                let way: Vec<Vec3> = (0..=48)
                    .map(|j| {
                        let a = j as f32 / 48.0 * TAU;
                        at + (x * a.cos() * 1.02 + y * a.sin() * 0.95) * big
                            + n * ((BALL * BALL - big * big).max(0.0).sqrt() + 0.12)
                    })
                    .collect();
                tube(
                    &mut tris,
                    LID,
                    &way,
                    |t| fat * (1.0 + beads * (t * TAU * 44.0).sin()),
                    12,
                    560,
                );
            }
        }
        if !whole {
            tris.retain(|t| t.kind != LID);
        }
        let thick = 16.0;
        let bar = vec3(0.0, FOOT.y - thick, FOOT.z);
        let run = vec3(0.90, -0.10, -0.43).normalize();
        let fore = run.cross(Vec3::Y).normalize();
        let fore = if fore.z < 0.0 { -fore } else { fore };
        crate::macaw::branch(&mut tris, BARK, [bar, run, fore], thick);
        let legs = [1.0f32, -1.0].map(|side| foot(&mut tris, side, [bar, run, fore], thick));

        let mut kept: Vec<Feather3> = Vec::new();
        let mut put = |tris: &mut Vec<Tri>, mut f: Feather3, l: &Loft| {
            if matches!(f.kind, DOWNY | THIGH | BRISTLE) {
                let many = match f.kind {
                    BRISTLE => 14,
                    _ => (20.0 + 2.4 * f.vane.long) as usize,
                };
                let dye = |v: f32, s: f32| tint(&f, v * 0.8, s * 0.4) * (0.50 + 0.62 * v);
                fluff(tris, &f, l, 4.6, many, dye, rng);
                f.rise[0] -= 0.1;
                f.rise[1] *= 0.6;
                if f.kind == BRISTLE {
                    return;
                }
            }
            let rows = (f.vane.long / 2.5).clamp(6.0, 70.0) as usize;
            let mut grid = Vec::with_capacity((rows + 1) * 9);
            f.grid(l, 8, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                });
            });
            // Where the skin folds in on itself a feather would tear.
            let far = 3.0 * f.vane.long / rows as f32 + 1.0;
            if (0..rows * 9).any(|k| grid[k].p.distance(grid[k + 9].p) > far) {
                return;
            }
            quilt(tris, grid, 8, rows, PLUME + kept.len() as u16);
            kept.push(f);
        };
        if whole {
            for f in dress(&body, false) {
                put(&mut tris, f, &body);
            }
            let l = hood();
            for f in bristles(&l) {
                put(&mut tris, f, &l);
            }
            for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
                let flip = vec3(side, 1.0, 1.0);
                let l = drumstick(HIP * flip, HOCK * flip);
                for f in stocking(&l, 60 + i as u64) {
                    put(&mut tris, f, &l);
                }
            }
        }
        println!("{} feathers", kept.len());
        if !whole {
            crate::crow_inside::build(&mut tris, &body, legs, balls, coat_ == 0);
        }
        moss(&mut tris, [bar, run, fore], thick, 0.10, rng);
        Self {
            tris,
            feathers: kept,
            gaze,
            eye: balls,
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
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            let mut colour = tint(f, b.u, b.v) * b.shade;
            if b.shaft > 0.0 {
                colour = vec3(0.012, 0.0115, 0.0125);
            }
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let (rough, gloss) = match f.kind {
                QUILL | TAIL => (0.34, 0.045),
                COVERT | MANTLE => (0.46, 0.032),
                _ => (0.55, 0.022),
            };
            return make(colour, colour * 0.4, rough, gloss, n);
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            BARB => make(c.colour, c.colour * 0.5, 0.42, 0.030, c.n),
            MOSS => make(c.colour, c.colour * 0.6, 0.6, 0.02, c.n),
            SKIN => plain(Vec3::splat(0.007), 0.8, 0.008, c.n),
            LID => {
                let bead = (c.uv.y * 9.0).sin();
                plain(Vec3::splat(0.020 + 0.010 * bead), 0.4, 0.03, c.n)
            }
            UPPER | LOWER => {
                let p = c.colour;
                let h = c.uv.x;
                let run = noise(vec2(p.y * 4.0, p.z * 0.22)) + 0.5 * noise(vec2(p.y * 9.0, p.z));
                let dent = noise(vec2(p.y, p.z) * 0.55 + 4.0);
                let worn = smooth(26.0, 44.0, p.z);
                let pit = smooth(0.62, 0.9, noise(vec2(p.y, p.z) * 1.7 + 8.0)) * (0.2 + 0.6 * worn);
                // Fine scratches run every way over an old bill.
                let nick = smooth(
                    0.80,
                    0.95,
                    noise(vec2(p.y * 2.0 + p.z * 1.3, p.z * 0.5 - p.y)),
                );
                let colour = horn(p, h).lerp(vec3(0.10, 0.092, 0.080), 0.35 * pit + 0.30 * nick);
                let n = c.n + vec3(run * 0.02, run * 0.030 + dent * 0.03, dent * 0.03);
                make(
                    colour,
                    colour * 0.1,
                    0.25 + 0.05 * dent + 0.12 * worn,
                    0.046,
                    n.normalize(),
                )
            }
            LEG => {
                // Plates across the front, a smooth blade behind.
                let (u, s) = (c.uv.x * TAU, c.uv.y);
                let plate = (s / 3.4).fract();
                let front = smooth(-0.2, 0.3, c.n.z.max(c.n.y));
                let seam = smooth(0.0, 0.12, plate) * smooth(1.0, 0.90, plate);
                let bead = noise(vec2(u * 3.0, s * 1.6));
                let h = seam * front + (0.75 + 0.25 * bead) * (1.0 - front);
                let tilt = (0.5 - plate) * 0.45 * front;
                plain(
                    vec3(0.0075, 0.0070, 0.0070).lerp(vec3(0.030, 0.028, 0.029), h),
                    0.42,
                    0.04,
                    (c.n + vec3(0.0, tilt, tilt * 0.3) + Vec3::splat(bead * 0.05)).normalize(),
                )
            }
            CLAW => plain(Vec3::splat(0.011), 0.28, 0.05, c.n),
            BARK => {
                let (mut colour, n) = wood(c, 0.10);
                let p = c.uv * vec2(0.12, 0.065);
                let crust = noise(p + 90.0) + 0.5 * noise(p * 2.3) + 0.35 * noise(p * 7.0);
                let on = smooth(0.22, 0.36, crust);
                colour = (colour * 0.8).lerp(
                    vec3(0.36, 0.40, 0.34) * (0.75 + 0.35 * noise(c.uv * 1.7)),
                    on * 0.85,
                );
                plain(colour, 0.85, 0.02, n)
            }
            _ => {
                let i = usize::from(kind / 32);
                let d = (c.p - self.eye[i]) / BALL;
                let rho = d.cross(self.gaze[i]).length() * BALL / OPEN;
                let x = self.gaze[i].cross(Vec3::Y).normalize();
                let turn = d.dot(x).atan2(d.y);
                // Dark brown, a little warmer half way out.
                let line = 0.75 + 0.4 * noise(vec2(turn * 24.0, rho * 3.0));
                let brown = vec3(0.030, 0.0135, 0.0075)
                    .lerp(vec3(0.013, 0.0070, 0.0050), smooth(0.70, 0.98, rho));
                let colour = Vec3::splat(0.0015)
                    .lerp(brown * line, smooth(0.50, 0.55, rho))
                    .lerp(Vec3::splat(0.004), smooth(0.93, 1.0, rho));
                plain(colour, 0.03, 0.036, d)
            }
        }
    }
}
