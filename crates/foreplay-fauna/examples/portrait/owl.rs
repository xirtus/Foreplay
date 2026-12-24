//! A great horned owl on a mossy branch, in millimetres. It looks along +z,
//! its left is +x. Face, bars and tufts are measured from photographs in the
//! public domain (iNaturalist, CC0).

use crate::down::{BARB, fluff};
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{noise, quilt, tube, wood};
use crate::owl_inside;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, hair, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::owl::*;
use foreplay_fauna::{Feather3, Loft, Slice};
use std::f32::consts::{PI, TAU};

/// `hair` gives its strands this kind.
const MOSS: u16 = 1;
const SKIN: u16 = 2;
const BILL: u16 = 3;
const LID: u16 = 4;
const EYE_: u16 = 5;
const CLAW: u16 = 7;
const BARK: u16 = 8;
const PLUME: u16 = 64;

pub struct Owl {
    pub tris: Vec<Tri>,
    feathers: Vec<(Feather3, Vec3, f32)>,
    gaze: [Vec3; 2],
    eye: [Vec3; 2],
    /// Without its coat: then the white of the eye shows.
    bare: bool,
}

/// The hooked bill: `upper` or lower half.
fn bill(tris: &mut Vec<Tri>, upper: bool) {
    let ball = |y: f32, z: f32, up: f32, down: f32, wide: f32| Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    };
    let line = if upper {
        hook()
    } else {
        vec![
            ball(-19.0, -10.0, 4.0, 4.0, 5.5),
            ball(-23.0, -2.0, 4.0, 4.0, 5.0),
            ball(-28.0, 3.0, 2.8, 3.0, 3.6),
            ball(-31.5, 4.5, 0.6, 0.6, 1.0),
        ]
    };
    let mut l = Loft::new(&line, vec3(0.0, 1.0, 0.6));
    if upper {
        for side in [1.0f32, -1.0] {
            // The nostril, a round hole at the edge of the cere.
            l.swell.push((
                vec3(side * 5.0, -14.5, 7.6),
                vec3(-side * 3.0, 0.0, -2.2),
                1.7,
            ));
            l.swell
                .push((vec3(side * 4.5, -9.0, 4.0), vec3(side * 0.7, 0.4, 0.8), 4.5));
        }
    }
    let long = l.long();
    sheet(tris, BILL, 260, 300, |u, v| {
        let (a, r) = (v * long, u * TAU);
        let p = l.at(a, r);
        let mut c = corner(p, l.out(a.min(long - 1.0), r), p);
        c.uv = vec2(r, v);
        c
    });
}

impl Owl {
    /// On its branch, its head turned by `turn` radians to its left. `coat_`: 2
    /// whole, 1 its muscles, 0 opened.
    pub fn new(turn: f32, coat_: u8, rng: &mut Rng) -> Self {
        let (skull, body) = (head(false), trunk(false));
        let spin = Quat::from_rotation_y(turn);
        let turned = |p: Vec3| NECK + spin * (p - NECK);
        let mut tris = Vec::new();
        bill(&mut tris, true);
        bill(&mut tris, false);
        let skin = |tris: &mut Vec<Tri>, l: &Loft, from: f32, to: f32, n: [usize; 2]| {
            sheet(tris, SKIN, n[0], n[1], |u, v| {
                let (a, r) = (from + (to - from) * v * v.sqrt(), u * TAU - PI);
                let p = l.at(a, r);
                corner(p, l.out(a.max(1.6), r), p)
            });
        };
        skin(&mut tris, &skull, 0.0, 128.0, [300, 260]);
        let ears = [1.0f32, -1.0].map(|s| (tuft(s), s));
        for (l, _) in &ears {
            skin(&mut tris, l, 0.0, 50.0, [40, 40]);
        }
        let (mut eye, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let n = vec3(side * 0.13, 0.03, 1.0).normalize();
            let at = EYE * vec3(side, 1.0, 1.0);
            sheet(&mut tris, EYE_ + i as u16 * 32, 120, 90, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, Vec3::ZERO)
            });
            // Lids: a black rim, the upper one cuts across the top.
            let x = n.cross(Vec3::Y).normalize();
            let y = x.cross(n);
            for (big, fat) in [(OPEN, 0.7), (OPEN + 1.1, 0.8)] {
                let way: Vec<Vec3> = (0..=48)
                    .map(|j| {
                        let a = j as f32 / 48.0 * TAU;
                        let q = vec2(a.cos(), a.sin()) * big;
                        // Slanting down towards the bill.
                        let line = 7.6 + (big - OPEN) + 0.16 * q.x * -side;
                        let q = vec2(q.x, q.y.min(line));
                        at + x * q.x
                            + y * q.y
                            + n * ((BALL * BALL - q.length_squared()).max(0.0).sqrt() + 0.2)
                    })
                    .collect();
                tube(
                    &mut tris,
                    LID,
                    &way,
                    |t| fat * (1.0 + 0.06 * (t * TAU * 40.0).sin()),
                    14,
                    420,
                );
            }
            (eye[i], gaze[i]) = (turned(at), spin * n);
        }
        for c in tris.iter_mut().flat_map(|t| &mut t.c) {
            (c.p, c.n) = (turned(c.p), spin * c.n);
        }
        skin(&mut tris, &body, 0.0, 400.0, [260, 400]);

        let thick = 21.0;
        let bar = vec3(0.0, -392.0, -112.0);
        let run = vec3(0.95, 0.10, -0.24).normalize();
        let fore = run.cross(Vec3::Y).normalize();
        let fore = if fore.z < 0.0 { -fore } else { fore };
        limb(&mut tris, [bar, run, fore], thick);

        let mut legs = Vec::new();
        let mut kept: Vec<(Feather3, Vec3, f32)> = Vec::new();
        let mut put = |tris: &mut Vec<Tri>, mut f: Feather3, l: &Loft, spin: Option<Quat>| {
            let go = |p: Vec3| if spin.is_some() { turned(p) } else { p };
            let at = l.at(f.root.x, f.root.y);
            let long = l.stretch(f.root.x + 0.5 * f.vane.long, f.root.y).x;
            let first = tris.len();
            if !matches!(f.kind, QUILL | TAIL | COVERT) {
                let thin = f.kind == DISC;
                let many = match f.kind {
                    DISC => 34.0,
                    MANTLE => 12.0 + 0.9 * f.vane.long,
                    _ => 22.0 + 1.6 * f.vane.long,
                } as usize;
                let half = f.vane.half[0];
                let dye = |v: f32, side: f32| {
                    let x = side * half * 0.6;
                    tint(&f, [v, side * 0.6, x, v * f.vane.long], at, long) * (0.62 + 0.42 * v)
                };
                fluff(tris, &f, l, if thin { 5.5 } else { 7.5 }, many, dye, rng);
                f.rise[0] -= 0.2;
                f.rise[1] *= 0.6;
            }
            if let Some(q) = spin {
                for c in tris[first..].iter_mut().flat_map(|t| &mut t.c) {
                    (c.p, c.n) = (turned(c.p), q * c.n);
                }
            }
            if f.kind == DISC {
                return;
            }
            let rows = (f.vane.long / 3.0).clamp(5.0, 70.0) as usize;
            let mut grid = Vec::with_capacity((rows + 1) * 9);
            f.grid(l, 8, rows, |p, uv| {
                grid.push(Corner {
                    p: go(p),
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
            kept.push((f, at, long));
        };
        if coat_ < 2 {
            tris.retain(|t| t.kind != SKIN && t.kind != LID);
        }
        for f in crown(&skull).into_iter().filter(|_| coat_ == 2) {
            put(&mut tris, f, &skull, Some(spin));
        }
        for (l, side) in ears.iter().filter(|_| coat_ == 2) {
            for f in ear(l, *side) {
                put(&mut tris, f, l, Some(spin));
            }
        }
        for f in dress(&body, false).into_iter().filter(|_| coat_ == 2) {
            put(&mut tris, f, &body, None);
        }
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let (lofts, claws) = foot(side, [bar, run, fore], thick);
            for way in claws {
                let size = |t: f32| 4.6 * (1.0 - t).powf(0.75) + 0.15;
                tube(&mut tris, CLAW, &way, size, 28, 90);
            }
            legs.push([
                lofts[0].at(lofts[0].long() - 52.0, 0.0),
                bar + run * side * 31.0 + Vec3::Y * (thick + 6.0),
            ]);
            for (k, l) in lofts.iter().enumerate() {
                if coat_ < 2 {
                    if k > 0 {
                        let way: Vec<Vec3> = (0..=8)
                            .map(|i| {
                                let a = l.long() * i as f32 / 8.0;
                                (l.at(a, 0.0) + l.at(a, PI)) * 0.5
                            })
                            .collect();
                        let knots = |t: f32| 3.4 + 0.9 * (t * 3.0 * TAU).cos();
                        tube(&mut tris, BONE, &way, knots, 24, 80);
                    }
                    continue;
                }
                skin(&mut tris, l, 0.0, l.long(), [40, 60]);
                let seed = 60 + (i * 8 + k) as u64;
                for f in shaggy(l, k == 0, seed) {
                    put(&mut tris, f, l, None);
                }
            }
        }
        if coat_ < 2 {
            for c in tris
                .iter_mut()
                .filter(|t| t.kind == BONE)
                .flat_map(|t| &mut t.c)
            {
                c.colour = inside::IVORY;
            }
            owl_inside::build(&mut tris, [legs[0], legs[1]], coat_ == 0);
        }
        println!("{} feathers", kept.len());
        moss(&mut tris, [bar, run, fore], thick, 0.40, rng);
        Self {
            tris,
            feathers: kept,
            gaze,
            eye,
            bare: coat_ < 2,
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
            let (f, at, long) = &self.feathers[usize::from(kind - PLUME)];
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            let mut colour = tint(f, [b.u, b.v, c.uv.x, c.uv.y], *at, *long) * b.shade;
            if b.shaft > 0.0 {
                colour = colour.lerp(DARK * 1.5, 0.6);
            }
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let stiff = matches!(f.kind, QUILL | TAIL);
            return make(
                colour,
                colour * 0.4,
                if stiff { 0.55 } else { 0.7 },
                if stiff { 0.025 } else { 0.012 },
                n,
            );
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            BARB => make(c.colour, c.colour * 0.5, 0.6, 0.012, c.n),
            MOSS => make(c.colour, c.colour * 0.6, 0.6, 0.02, c.n),
            SKIN if c.colour.z > -40.0 && c.colour.y > -36.0 => {
                plain(mask(c.colour) * 0.6, 0.9, 0.005, c.n)
            }
            SKIN => plain(DARK * 1.2, 0.9, 0.005, c.n),
            LID => plain(Vec3::splat(0.013), 0.55, 0.02, c.n),
            BILL => {
                let p = c.colour;
                let v = c.uv.y;
                let line = noise(vec2(p.x * 2.2, p.y * 0.25)) + 0.5 * noise(vec2(p.x * 6.0, p.y));
                let blot = noise(vec2(p.x, p.y) * 0.35);
                let cere = smooth(0.42, 0.36, v);
                let horn = vec3(0.030, 0.034, 0.041)
                    .lerp(
                        vec3(0.115, 0.125, 0.140),
                        smooth(-0.3, 0.8, blot + 0.4 * line),
                    )
                    .lerp(Vec3::splat(0.010), smooth(0.72, 0.95, v));
                let grain = noise(vec2(p.x, p.y) * 3.0) + 0.5 * noise(vec2(p.y, p.z) * 7.0);
                let colour = horn.lerp(vec3(0.036, 0.035, 0.036) * (1.0 + 0.3 * grain), cere);
                let n = c.n
                    + vec3(line * 0.05, blot * 0.03, 0.0) * (1.0 - cere)
                    + Vec3::splat(grain * 0.10 * cere);
                make(
                    colour,
                    colour * 0.1,
                    0.24 + 0.25 * cere,
                    0.045,
                    n.normalize(),
                )
            }
            CLAW => {
                let g = noise(vec2(c.uv.x * 30.0, c.uv.y * 0.25));
                plain(
                    Vec3::splat(0.012 + 0.006 * g),
                    0.24 + 0.05 * g,
                    0.05,
                    (c.n + Vec3::splat(g * 0.03)).normalize(),
                )
            }
            BARK => {
                let (mut colour, n) = wood(c, 0.25);
                // Pale lichen in crusts.
                let p = c.uv * vec2(0.10, 0.055);
                let crust = noise(p + 40.0) + 0.5 * noise(p * 2.3) + 0.3 * noise(p * 7.0);
                let on = smooth(0.42, 0.54, crust);
                colour = colour.lerp(
                    vec3(0.34, 0.41, 0.36) * (0.8 + 0.3 * noise(c.uv * 1.7)),
                    on * 0.85,
                );
                plain(colour, 0.85, 0.02, n)
            }
            _ => {
                let i = usize::from(kind / 32);
                let d = (c.p - self.eye[i]) / BALL;
                let rho = d.cross(self.gaze[i]).length() * BALL / OPEN;
                let x = self.gaze[i].cross(Vec3::Y).normalize();
                let turn = d.dot(x).atan2(d.dot(x.cross(self.gaze[i])));
                // Fibres that run in towards a wide pupil, and a dark limb.
                let line = noise(vec2(turn * 26.0, rho * 2.2))
                    + 0.6 * noise(vec2(turn * 60.0, rho * 4.0 + 7.0));
                let blot = noise(vec2(turn.cos() * 4.0, turn.sin() * 4.0) * (0.5 + rho));
                let gold = vec3(0.74, 0.46, 0.030)
                    .lerp(vec3(0.66, 0.54, 0.075), smooth(0.60, 0.92, rho))
                    * (0.92 + 0.13 * line + 0.10 * blot);
                let inner = smooth(0.62, 0.50, rho);
                let colour = Vec3::splat(0.0015)
                    .lerp(
                        gold.lerp(vec3(0.50, 0.22, 0.010), 0.55 * inner),
                        smooth(0.475, 0.500, rho + 0.004 * line),
                    )
                    .lerp(Vec3::splat(0.006), smooth(0.93, 1.02, rho));
                if self.bare && (rho > 1.03 || d.dot(self.gaze[i]) < 0.0) {
                    return None;
                }
                // Under the brow the lids throw a shade on the ball.
                let top = smooth(0.35, 0.95, d.dot(x.cross(self.gaze[i])).abs() * BALL / OPEN);
                plain(colour * (1.0 - 0.35 * top), 0.03, 0.030, d)
            }
        }
    }
}

/// The branch, an old one with rough bark.
fn limb(tris: &mut Vec<Tri>, frame: [Vec3; 3], thick: f32) {
    crate::macaw::branch(tris, BARK, frame, thick);
}

/// Cushions of moss along the top of a branch, `rich` how much of it.
pub fn moss(
    tris: &mut Vec<Tri>,
    [bar, run, fore]: [Vec3; 3],
    thick: f32,
    rich: f32,
    rng: &mut Rng,
) {
    let up = fore.cross(run).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    for _ in 0..170_000 {
        let (x, a) = ((rng.next() - 0.5) * 900.0, (rng.next() - 0.5) * 4.4);
        let q = vec2(x * 0.016, a * 0.9);
        let thickly = noise(q + 30.0) + 0.5 * noise(q * 2.7) + rich * a.cos();
        if thickly < 0.15 + 0.3 * rng.next() {
            continue;
        }
        let n = up * a.cos() + fore * a.sin();
        let sag = 0.00016 * x * x;
        let root = bar + run * x - up * sag
            + fore * 0.0003 * x * x
            + n * (thick * (1.0 - 0.0007 * x) - 2.0);
        let stray = vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5);
        let long = (3.0 + 6.0 * rng.next()) * (0.6 + 0.8 * thickly);
        let g = 0.7 + 0.6 * rng.next();
        hair(
            tris,
            root,
            (n + stray * 1.3).normalize() * long,
            stray * 2.0 + Vec3::Y * -1.2,
            0.24,
            [vec3(0.030, 0.050, 0.010) * g, vec3(0.150, 0.215, 0.030) * g],
            rng,
        );
    }
}
