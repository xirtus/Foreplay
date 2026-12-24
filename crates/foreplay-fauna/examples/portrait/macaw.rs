//! A scarlet macaw on a branch, in millimetres. It looks along +z, its left is
//! +x. Outline, colours and the course of the feathers are measured from
//! photographs in the public domain (iNaturalist, CC0), the bones behind them
//! from Hargrave 1970 and the outer sizes from AVONET.

use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw_inside;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{PLAIN, bent, corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{AnimalEye, EyeRecipe, IrisMaps};
use foreplay_fauna::macaw::*;
pub use foreplay_fauna::shape::{luck as hash, spots as noise};
use foreplay_fauna::wing::{Held, Wing};
use foreplay_fauna::{Feather3, Loft, Slice, coat};
use std::f32::consts::{PI, TAU};

const FACE: u16 = 1;
const UPPER: u16 = 2;
const LOWER: u16 = 3;
const EYE: u16 = 4;
const FOOT: u16 = 5;
const CLAW: u16 = 6;
const BARK: u16 = 7;
/// What the opened bird leaves off.
const BARE: u16 = 8;
const PLUME: u16 = 64;

pub fn tube(
    tris: &mut Vec<Tri>,
    kind: u16,
    way: &[Vec3],
    size: impl Fn(f32) -> f32,
    around: usize,
    rows: usize,
) {
    let n = way.len() - 1;
    let at = |t: f32| {
        let x = (t * n as f32).clamp(0.0, n as f32 - 0.001);
        let (i, f) = (x as usize, x.fract());
        let get = |k: isize| way[(i as isize + k).clamp(0, n as isize) as usize];
        let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
        ((q * 2.0)
            + (r - p) * f
            + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
            + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
            * 0.5
    };
    let surf = |u: f32, v: f32| {
        let d = (at((v + 0.01).min(1.0)) - at((v - 0.01).max(0.0))).normalize_or(Vec3::Y);
        let x = d.cross(vec3(0.31, 0.2, 0.93)).normalize();
        let y = d.cross(x);
        at(v) + (x * (u * TAU).cos() + y * (u * TAU).sin()) * size(v)
    };
    let long: f32 = way.windows(2).map(|w| w[0].distance(w[1])).sum();
    sheet(tris, kind, around, rows, |u, v| {
        let mut c = corner(surf(u, v), Vec3::Y, Vec3::ZERO);
        c.n = (c.p - at(v)).normalize_or(Vec3::Y);
        c.uv = vec2(u, v * long);
        c
    });
}

/// The faces of a feather from its grid; the corners learn which way it runs
/// across.
pub fn quilt(tris: &mut Vec<Tri>, mut grid: Vec<Corner>, across: usize, rows: usize, kind: u16) {
    let at = |i: usize, j: usize| j * (across + 1) + i;
    for j in 0..=rows {
        for i in 0..=across {
            let dx = grid[at((i + 1).min(across), j)].p - grid[at(i.saturating_sub(1), j)].p;
            let dy = grid[at(i, (j + 1).min(rows))].p - grid[at(i, j.saturating_sub(1))].p;
            grid[at(i, j)].n = dy.cross(dx).normalize_or(Vec3::Y);
            grid[at(i, j)].colour = dx.normalize_or(Vec3::X);
        }
    }
    for j in 0..rows {
        for k in 0..across {
            let [a, b, c, d] = [at(k, j), at(k + 1, j), at(k, j + 1), at(k + 1, j + 1)];
            for t in [[a, b, c], [b, d, c]] {
                tris.push(Tri {
                    c: t.map(|k| grid[k]),
                    kind,
                });
            }
        }
    }
}

/// Feathers over a body, or over a wing: only the way to a place differs.
struct Bird {
    body: Loft,
    thigh: [Loft; 2],
    feathers: Vec<Feather3>,
}

/// Whether a feather's normal, from its corners at the root and one at the
/// tip, is on the side of `out`.
pub fn top([a, b, c]: [Vec3; 3], out: Vec3) -> bool {
    (c - a).cross(b - a).dot(out) > 0.0
}

/// One half of the bill.
pub fn bill(tris: &mut Vec<Tri>, kind: u16, line: &[Slice], back: Vec3, square: f32) {
    let mut l = Loft::new(line, back);
    l.square = square;
    let long = l.long();
    sheet(tris, kind, 72, 90, |u, v| {
        let (a, r) = (v * long, u * TAU);
        let mut c = corner(l.at(a, r), l.out(a.min(long - 1.0), r), Vec3::ZERO);
        c.uv = vec2(r, v);
        c
    });
}

/// Two toes ahead and two behind, closed round a branch.
pub fn toes(
    tris: &mut Vec<Tri>,
    [foot, claw]: [u16; 2],
    [bar, run, fore]: [Vec3; 3],
    thick: f32,
    side: f32,
    apart: f32,
    fat: f32,
) {
    for (x, ahead, long) in [
        (5.0, 1.0, 1.75),
        (-6.5, 1.0, 1.30),
        (7.0, -1.0, 1.55),
        (-4.0, -1.0, 1.15),
    ] {
        let x = x * side * fat;
        let on = |a: f32, r: f32, wide: f32| {
            let a = a * ahead;
            bar + run * (side * apart + x * wide) + Vec3::Y * (a.cos() * r) + fore * (a.sin() * r)
        };
        let r = thick + 4.4 * fat;
        let way: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                // It arches over every joint.
                on(
                    t * long,
                    r + 1.0 * (t * 3.0 * PI).sin().abs(),
                    0.35 + 1.2 * t,
                )
            })
            .collect();
        tube(
            tris,
            foot,
            &way,
            |t| (5.0 - 1.2 * t + 0.35 * (t * 3.0 * TAU).cos()) * fat,
            28,
            110,
        );
        let nail: Vec<Vec3> = (0..=6)
            .map(|i| {
                let t = i as f32 / 6.0;
                on(
                    long - 0.06 + t * 0.62,
                    r + 1.6 + 3.0 * (t * PI).sin() - 5.0 * t * t,
                    1.55 + 0.1 * t,
                )
            })
            .collect();
        tube(
            tris,
            claw,
            &nail,
            |t| (3.1 * (1.0 - t).powf(0.7) + 0.12) * fat,
            18,
            40,
        );
    }
}

/// A branch with bark: `run` is its way, `fore` across it.
pub fn branch(tris: &mut Vec<Tri>, kind: u16, [bar, run, fore]: [Vec3; 3], thick: f32) {
    let up = fore.cross(run).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    let bark = |u: f32, v: f32| {
        let (a, x) = (u * TAU, (v - 0.5) * 1500.0);
        let p = vec2(a * 6.0, x * 0.055);
        let crack = (1.0 - rough(p * vec2(1.0, 0.7)).abs() * 1.5)
            .max(0.0)
            .powi(3);
        let r = thick - 1.0 + 1.3 * rough(vec2(a.cos() * 1.4 + 9.0, x * 0.02)) - 1.9 * crack
            + 0.35 * noise(p * 7.0);
        let r = r * (1.0 - 0.0007 * x);
        let sag = 0.00016 * x * x;
        bar + run * x + up * (a.cos() * r - sag) + fore * (a.sin() * r + 0.0003 * x * x)
    };
    sheet(tris, kind, 240, 2600, |u, v| {
        let mut c = corner(bark(u, v), bent(bark, u, v), Vec3::ZERO);
        c.uv = vec2(u * 38.0, v * 1500.0);
        c
    });
}

/// Colour and lean of bark, with moss: `more` of it, 0 for a little.
pub fn wood(c: &Corner, more: f32) -> (Vec3, Vec3) {
    let p = c.uv * vec2(0.22, 0.12);
    let crack = (1.0
        - rough(vec2(c.uv.x / 38.0 * TAU * 6.0, (c.uv.y - 750.0) * 0.055) * vec2(1.0, 0.7)).abs()
            * 1.5)
        .max(0.0)
        .powi(3);
    let base = vec3(0.17, 0.125, 0.090).lerp(vec3(0.30, 0.27, 0.23), smooth(-0.4, 0.9, rough(p)));
    let moss = smooth(0.25, 0.8, rough(p * 0.55 + 20.0) + 0.5 * c.n.y + more);
    let colour = base.lerp(vec3(0.075, 0.105, 0.020), moss * 0.8)
        * (1.0 - 0.75 * crack)
        * (0.85 + 0.25 * noise(c.uv * 3.0));
    let g = vec3(
        noise(c.uv * 2.6),
        noise(c.uv * 2.6 + 4.0),
        noise(c.uv * 2.6 + 9.0),
    );
    (colour, (c.n + g * 0.22).normalize())
}

pub struct Macaw {
    pub tris: Vec<Tri>,
    bird: Bird,
    iris: IrisMaps,
    gaze: [Vec3; 2],
    eye: [Vec3; 2],
    /// Which feathers' normals are on their own upper side.
    up: Vec<bool>,
}

impl Macaw {
    /// On its branch, or in the air at that place of a beat. `coat`: 2 whole, 1
    /// its muscles, 0 opened.
    pub fn new(beat: Option<f32>, coat_: u8, rng: &mut Rng) -> Self {
        let whole = coat_ == 2;
        let body = trunk(beat.is_some());
        let mut tris = Vec::new();
        let mut feathers = if whole {
            dress(&body, beat.is_some())
        } else {
            Vec::new()
        };
        // Skin: seen on the face, dark under the feathers.
        sheet(&mut tris, FACE, 300, 360, |u, v| {
            let r = u * TAU - PI;
            // The bill sits deepest at the corner of the mouth.
            let front = 1.0
                + 9.0 * (-((r.abs() - 1.78) / 0.42).powi(2)).exp()
                + 0.7 * noise(vec2(r * 9.0, 2.0));
            let a = front + v * v.sqrt() * (300.0 - front);
            let n = body.out(a, r);
            let near = bare(a, r) < 0.6 && a < 70.0;
            // Fine folds, in rows that follow the eye.
            let e = vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 27.0);
            let ring = e.length();
            let fold = if near {
                crease(e) * smooth(6.0, 14.0, ring) * smooth(0.0, 9.0, a - front)
            } else {
                0.0
            };
            let socket = -2.6 * smooth(9.0, 4.0, ring);
            let mut c = corner(
                body.at(a, r) + n * (fold * 0.70 + socket - if near { 0.0 } else { 0.6 }),
                n,
                Vec3::ZERO,
            );
            c.uv = vec2(a, r);
            c
        });
        // Close the front, behind the bill.
        let (mut eye, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let r = side * EYE_AT.y;
            let n = (body.out(EYE_AT.x, r) + Vec3::Z * 0.10).normalize();
            let at = body.at(EYE_AT.x, r) - n * (BALL - 0.6);
            (eye[i], gaze[i]) = (at, n);
            sheet(&mut tris, EYE + (i as u16) * 32, 60, 40, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, Vec3::ZERO)
            });
            // The lids: a grey, beaded ring.
            let x = n.cross(Vec3::Y).normalize();
            let y = x.cross(n);
            for (k, (big, fat)) in [(4.7, 0.75), (5.9, 0.62)].into_iter().enumerate() {
                let way: Vec<Vec3> = (0..=40)
                    .map(|j| {
                        let a = j as f32 / 40.0 * TAU;
                        at + (x * a.cos() + y * a.sin() * 0.94) * big
                            + n * (BALL * BALL - big * big).max(0.0).sqrt()
                                * (1.0 - 0.02 * k as f32)
                            + n * 0.15
                    })
                    .collect();
                tube(&mut tris, FACE, &way, |_| fat, 10, 160);
            }
        }
        if !whole {
            tris.retain(|t| t.kind != FACE);
        }
        // The upper half, hooked, and the scoop under it.
        bill(&mut tris, UPPER, UPPER_BILL, Vec3::Y, 0.86);
        bill(&mut tris, LOWER, LOWER_BILL, Vec3::Y, 0.80);
        // Legs: a feathered thigh, a short shank, two toes ahead, two behind.
        let bar = vec3(0.0, -252.0, -92.0);
        let thick = 17.0;
        // It runs across the picture; the bird sits a little askew on it.
        let run = vec3(0.60, 0.05, -0.80).normalize();
        let fore = run.cross(Vec3::Y).normalize() * -1.0;
        let fore = if fore.z < 0.0 { -fore } else { fore };
        if let Some(beat) = beat {
            return Self::aloft(beat, body, tris, feathers, (eye, gaze));
        }
        let (mut thigh, mut legs) = (Vec::new(), Vec::new());
        for side in [1.0f32, -1.0] {
            let hip = body.at(200.0, side * 2.45) - body.out(200.0, side * 2.45) * 16.0;
            let heel = bar + run * side * 25.0 + Vec3::Y * (thick + 21.0) - fore * 7.0;
            let l = Loft::new(
                &[
                    Slice {
                        at: hip,
                        up: 17.0,
                        down: 19.0,
                        wide: 17.0,
                    },
                    Slice {
                        at: hip.lerp(heel, 0.45),
                        up: 13.0,
                        down: 14.0,
                        wide: 13.0,
                    },
                    Slice {
                        at: heel.lerp(hip, 0.10),
                        up: 7.5,
                        down: 7.5,
                        wide: 7.5,
                    },
                    Slice {
                        at: heel - Vec3::Y * 6.0,
                        up: 4.5,
                        down: 4.5,
                        wide: 4.5,
                    },
                ],
                Vec3::Z,
            );
            thigh.push(l);
            let sole = bar + run * side * 25.0 + Vec3::Y * (thick + 4.5);
            legs.push([heel, sole]);
            tube(
                &mut tris,
                if whole { FOOT } else { BARE },
                &[heel + Vec3::Y * 6.0, heel.lerp(sole, 0.5) - fore, sole],
                |t| 5.2 - 0.6 * (t * PI).sin(),
                28,
                60,
            );
            toes(
                &mut tris,
                [FOOT, CLAW],
                [bar, run, fore],
                thick,
                side,
                25.0,
                1.0,
            );
        }
        for (i, l) in thigh.iter().enumerate().filter(|_| whole) {
            let own = coat(l, 60 + i as u64, [2.0, l.long() - 7.0], |a, r, _| {
                Some(plume(
                    vec2(a, r),
                    THIGH + 32 * (i as u8 + 1),
                    vane(15.0, 4.6, 0.7),
                    [0.2, 1.8],
                ))
            });
            feathers.extend(own);
        }
        if !whole {
            tris.retain(|t| t.kind != BARE);
            macaw_inside::build(&mut tris, &body, [legs[0], legs[1]], eye, coat_ == 0);
        }
        branch(&mut tris, BARK, [bar, run, fore], thick);
        let thigh: [Loft; 2] = [thigh.remove(0), thigh.remove(0)];
        let mut up = Vec::new();
        for (i, f) in feathers.iter().enumerate() {
            let l = if f.kind >= 32 {
                &thigh[usize::from(f.kind / 32 - 1)]
            } else {
                &body
            };
            let rows = (f.vane.long / 4.0).clamp(7.0, 90.0) as usize;
            let across = 8;
            let mut grid = Vec::with_capacity((rows + 1) * (across + 1));
            f.grid(l, across, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                })
            });
            up.push(top(
                [0, across, 9 * rows].map(|k| grid[k].p),
                l.out(f.root.x, f.root.y),
            ));
            quilt(&mut tris, grid, across, rows, PLUME + i as u16);
        }
        for f in &mut feathers {
            f.kind %= 32;
        }
        println!("{} feathers", feathers.len());
        let _ = rng;
        let iris = IrisMaps::grow(&EyeRecipe::animal(AnimalEye::Macaw, 3).iris, 1024, 128);
        Self {
            tris,
            bird: Bird {
                body,
                thigh,
                feathers,
            },
            iris,
            gaze,
            eye,
            up,
        }
    }

    /// The same bird on open wings, in the pose that the game's has there.
    fn aloft(
        beat: f32,
        body: Loft,
        mut tris: Vec<Tri>,
        mut feathers: Vec<Feather3>,
        (mut eye, mut gaze): ([Vec3; 2], [Vec3; 2]),
    ) -> Self {
        let mut flight = flight(Vec3::ZERO, 0.0, 1.0);
        (flight.beat, flight.phase, flight.bank) = (1.0, beat, 0.22);
        let pose = flight.pose();
        let bend = |p: Vec3, (bones, weights): Held| -> Vec3 {
            let mut sum = Vec3::ZERO;
            for (b, w) in bones.into_iter().zip(weights) {
                let (turn, start) = pose.joints[usize::from(b)];
                sum += (start + turn * (p * 0.001 - flight.rest[usize::from(b)])) * w * 1000.0;
            }
            sum
        };
        for side in [1.0f32, -1.0] {
            let hock = body.at(212.0, side * 2.72);
            let foot = hock + vec3(0.0, -3.0, -26.0);
            tube(
                &mut tris,
                FOOT,
                &[hock, hock.lerp(foot, 0.5), foot],
                |_| 5.0,
                24,
                40,
            );
            for (turn, long) in [(-0.24f32, 40.0f32), (0.05, 46.0), (0.32, 34.0)] {
                let way = vec3(turn.sin(), 0.0, -turn.cos()) * long;
                let bow = [0.0, 0.25, 0.5, 0.75, 1.0]
                    .map(|t: f32| foot + way * t - Vec3::Y * 7.0 * (t * PI).sin());
                tube(
                    &mut tris,
                    FOOT,
                    &bow,
                    |t| 4.4 * (1.0 - 0.3 * t) + 0.3 * (t * 3.0 * TAU).cos(),
                    24,
                    70,
                );
                let nail =
                    [0.0, 0.5, 1.0].map(|t: f32| bow[4] + way * 0.30 * t - Vec3::Y * 6.0 * t * t);
                tube(
                    &mut tris,
                    CLAW,
                    &nail,
                    |t| 2.8 * (1.0 - t).powf(0.7) + 0.1,
                    16,
                    24,
                );
            }
        }
        // Trunk and head, by how far back they lie.
        for c in tris.iter_mut().flat_map(|t| &mut t.c) {
            let on = held(5.0 - c.p.z);
            let tip = bend(c.p + c.n, on);
            c.p = bend(c.p, on);
            c.n = (tip - c.p).normalize_or(c.n);
        }
        for i in 0..2 {
            let tip = bend(eye[i] + gaze[i], lone(1));
            eye[i] = bend(eye[i], lone(1));
            gaze[i] = (tip - eye[i]).normalize();
        }
        let lay = |tris: &mut Vec<Tri>,
                   f: &Feather3,
                   grid: Vec<(Vec3, Vec2)>,
                   rows: usize,
                   i: usize,
                   on: &dyn Fn(f32) -> Held| {
            let long = f.vane.long;
            let grid = grid
                .into_iter()
                .map(|(p, uv)| Corner {
                    p: bend(p, on(uv.y / long)),
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                })
                .collect();
            quilt(tris, grid, 8, rows, PLUME + i as u16);
        };
        let mut up = Vec::new();
        for (i, f) in feathers.iter().enumerate() {
            let rows = (f.vane.long / 4.0).clamp(7.0, 90.0) as usize;
            let mut grid = Vec::with_capacity((rows + 1) * 9);
            f.grid(&body, 8, rows, |p, uv| grid.push((p, uv)));
            up.push(top(
                [0, 8, 9 * rows].map(|k| grid[k].0),
                body.out(f.root.x, f.root.y),
            ));
            let on = if f.kind == TAIL {
                lone(2)
            } else {
                held(f.root.x)
            };
            lay(&mut tris, f, grid, rows, i, &|_| on);
        }
        for side in [1.0f32, -1.0] {
            let w = Wing { arm: &ARMS, side };
            for laid in wing(side) {
                let mut f = laid.feather.clone();
                f.root = laid.root;
                let rows = (f.vane.long / 4.0).clamp(7.0, 80.0) as usize;
                let x = laid.root.x;
                let far = f.kind == HAND_QUILL;
                let grid = laid.grid(&w, 8, rows);
                up.push(top([0, 8, 9 * rows].map(|k| grid[k].0), Vec3::Y));
                let on = |v: f32| if far { w.quill(x, v) } else { w.held(x) };
                lay(&mut tris, &f, grid, rows, feathers.len(), &on);
                feathers.push(f);
            }
            sheet(&mut tris, PLAIN, 60, 160, |u, v| {
                let x = -22.0 + 284.0 * v;
                let s = (2.0 * u - 1.0) * 70.0 * (1.0 - 0.4 * v);
                let on = w.held(x);
                let p = bend(w.skin(x, s), on);
                let n = bend(w.skin(x, s) + w.out(x, s), on) - p;
                corner(p, n.normalize_or(Vec3::Y), SCARLET * 0.6)
            });
        }
        println!("{} feathers", feathers.len());
        let bare = || Loft::new(UPPER_BILL, Vec3::Y);
        Self {
            tris,
            bird: Bird {
                body,
                thigh: [bare(), bare()],
                feathers,
            },
            iris: IrisMaps::grow(&EyeRecipe::animal(AnimalEye::Macaw, 3).iris, 1024, 128),
            gaze,
            eye,
            up,
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, front: bool, fine: f32) -> Option<Matter> {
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
            let f = &self.bird.feathers[usize::from(kind - PLUME)];
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            // On the wing and under the tail the two faces differ.
            let below = front == self.up[usize::from(kind - PLUME)];
            let colour = if f.kind >= HAND_QUILL || (f.kind == TAIL && below) {
                tint(f, b.u, b.v, below)
            } else {
                dye(f, b.u, b.v).0
            };
            let quill = if matches!(
                f.kind,
                SECOND | PRIMARY | TAIL | GREATER | HAND_QUILL | ARM_QUILL | TEAL
            ) {
                vec3(0.018, 0.014, 0.014)
            } else {
                colour * 0.75 + Vec3::splat(0.012)
            };
            let colour = colour.lerp(quill, b.shaft) * b.shade;
            // Grey down at the root, seen where the coat parts.
            let colour = colour.lerp(
                Vec3::splat(0.16),
                smooth(f.vane.down, 0.4 * f.vane.down, b.u) * 0.8,
            );
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let big = matches!(
                f.kind,
                SECOND | PRIMARY | TAIL | GREATER | ALULA | HAND_QUILL | ARM_QUILL | TEAL
            );
            return Some(Matter {
                colour,
                through: colour * if b.shaft > 0.0 { 0.0 } else { 0.38 },
                rough: match (big, b.shaft > 0.0) {
                    (true, true) => 0.35,
                    (true, false) => 0.44,
                    (false, _) => 0.72,
                },
                gloss: if big { 0.045 } else { 0.014 },
                n,
                film: Vec2::ZERO,
            });
        }
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = inside::look(kind, c);
                plain(colour, rough, gloss, n)
            }
            FACE => {
                // Warm white, pink in the folds.
                let (a, r) = (c.uv.x, c.uv.y);
                let bump = vec2(c.p.y, c.p.z);
                let e = vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 27.0);
                if a > 75.0 && a < 299.0 {
                    return plain(vec3(0.10, 0.03, 0.02), 0.8, 0.02, c.n);
                }
                let k = crease(e);
                let skin = vec3(0.56, 0.455, 0.40).lerp(
                    vec3(0.27, 0.155, 0.130),
                    smooth(0.15, -0.95, k) * smooth(5.0, 13.0, e.length()),
                );
                // Rows of tiny feathers, like stitches.
                let row = (e.length() + 2.0 * noise(e * 0.13)) / 3.1;
                let along = e.y.atan2(e.x) * 9.0 * row.floor().max(1.0) * 0.62;
                let stitch = smooth(0.10, 0.03, (row.fract() - 0.5).abs())
                    * smooth(0.45, 0.8, (along * PI).sin())
                    * smooth(0.0, 0.25, hash(row.floor(), along.floor()) - 0.2);
                let skin = skin.lerp(
                    vec3(0.20, 0.012, 0.010),
                    0.60 * stitch * smooth(9.0, 13.0, e.length()) * smooth(40.0, 20.0, e.length()),
                );
                let grain = vec3(
                    noise(bump * 6.0),
                    noise(bump * 6.0 + 9.0),
                    noise(bump * 6.0 + 4.0),
                );
                let g = 0.35;
                let d = vec2(crease(e + Vec2::X * g) - k, crease(e + Vec2::Y * g) - k) / g;
                let n = c.n + vec3(0.0, d.y * 0.32, d.x * 0.32) + grain * 0.06;
                plain(
                    skin * (0.94 + 0.08 * noise(bump * 3.0)),
                    0.52,
                    0.035,
                    n.normalize(),
                )
            }
            UPPER => {
                let (r, v) = (c.uv.x, c.uv.y);
                let low = smooth(
                    1.05,
                    1.35,
                    if r > PI { TAU - r } else { r } - 1.3 * (v - 0.10),
                );
                let horn = vec3(0.56, 0.465, 0.32)
                    .lerp(vec3(0.38, 0.28, 0.17), smooth(0.35, 0.85, v) * 0.6);
                // Growth rings, scratches, a stain or two.
                let p = vec2(c.p.y, c.p.z);
                let ring = 0.94
                    + 0.05 * noise(vec2(v * 46.0, r * 1.2))
                    + 0.03 * noise(vec2(v * 170.0, r * 2.0));
                let stain = smooth(0.55, 1.2, rough(p * 0.16 + 3.0)) * 0.45;
                let black = (low * smooth(0.46, 0.34, v + 0.05 * noise(p * 0.3)))
                    .max(smooth(0.80, 0.97, v) * 0.85);
                let colour = (horn * ring)
                    .lerp(vec3(0.20, 0.13, 0.08), stain)
                    .lerp(vec3(0.022, 0.020, 0.020), black);
                let nick = vec3(
                    noise(p * 1.7),
                    noise(p * vec2(0.8, 2.9)),
                    noise(p * 2.3 + 5.0),
                ) * 0.035;
                plain(
                    colour,
                    0.34 + 0.10 * noise(p * 0.5),
                    0.045,
                    (c.n + nick).normalize(),
                )
            }
            LOWER => {
                let p = vec2(c.p.y, c.p.z);
                let dust = 0.012 + 0.012 * rough(p * vec2(0.5, 1.4));
                let nick = vec3(
                    noise(p * 1.5),
                    noise(p * vec2(0.8, 2.4)),
                    noise(p * 2.0 + 5.0),
                ) * 0.05;
                plain(
                    Vec3::splat(0.020 + dust),
                    0.40,
                    0.045,
                    (c.n + nick).normalize(),
                )
            }
            FOOT => {
                // Rings of plates in front, beads behind.
                let (u, s) = (c.uv.x * TAU, c.uv.y);
                let plate = (s / 2.1).fract();
                let bead = vec2(u * 3.2, s * 1.25);
                let front = smooth(-0.1, 0.4, c.n.y);
                let seam = smooth(0.0, 0.16, plate) * smooth(1.0, 0.84, plate);
                let grain = smooth(0.0, 0.5, noise(bead).abs());
                let h = seam * front + grain * (1.0 - front);
                let colour = vec3(0.030, 0.027, 0.027).lerp(vec3(0.115, 0.100, 0.095), h);
                let tilt = (0.5 - plate) * 0.8 * front;
                plain(
                    colour,
                    0.52,
                    0.04,
                    (c.n + vec3(0.0, tilt, tilt * 0.4) + Vec3::splat(noise(bead * 2.0) * 0.12))
                        .normalize(),
                )
            }
            CLAW => plain(
                Vec3::splat(0.018 + 0.012 * noise(vec2(c.uv.y * 0.6, c.uv.x * 20.0)).abs()),
                0.28,
                0.05,
                c.n,
            ),
            BARK => {
                let (colour, n) = wood(c, 0.0);
                plain(colour, 0.85, 0.025, n)
            }
            _ if kind % 32 == EYE => {
                // Our own iris, under a clear cornea.
                let i = usize::from(kind / 32);
                let d = (c.p - self.eye[i]) / BALL;
                let (n, x) = (self.gaze[i], self.gaze[i].cross(Vec3::Y).normalize());
                let q = vec2(d.dot(x), d.dot(x.cross(n)));
                let rho = q.length() / 0.70;
                let pupil = 0.40;
                let colour = if rho < pupil {
                    Vec3::splat(0.003)
                } else if rho < 1.0 && d.dot(n) > 0.0 {
                    let s = self
                        .iris
                        .sample((rho - pupil) / (1.0 - pupil), q.y.atan2(q.x));
                    let pale = vec3(0.52, 0.47, 0.22);
                    let lines = s.albedo / s.albedo.max_element().max(0.02);
                    pale * (0.55 + 0.45 * lines)
                        * (0.65 + 0.6 * s.shade.clamp(0.0, 1.0))
                        * smooth(1.0, 0.82, rho).max(0.10)
                        * smooth(pupil, pupil + 0.08, rho).max(0.2)
                } else {
                    vec3(0.05, 0.04, 0.035)
                };
                plain(colour, 0.06, 0.035, d)
            }
            _ => {
                debug_assert_eq!(kind, PLAIN);
                plain(c.colour, 0.6, 0.04, c.n)
            }
        }
    }
}

/// Height of the folds of the face round the eye: little rows of beads.
fn crease(e: Vec2) -> f32 {
    let warp = vec2(noise(e * 0.13), noise(e * 0.13 + 5.0)) * 2.4;
    let q = e + warp;
    let ring = (q.length() * 1.9).sin();
    let bead = noise(vec2(q.y.atan2(q.x) * 16.0, q.length() * 0.6));
    let far = smooth(8.0, 26.0, q.length());
    0.30 * ring + 0.35 * bead + (0.25 + 0.45 * far) * noise(q * vec2(0.62, 0.85))
}

impl Macaw {
    /// A place on the bird to look at.
    pub fn place(&self, a: f32, r: f32) -> Vec3 {
        let _ = &self.bird.thigh;
        self.bird.body.at(a, r)
    }
}
