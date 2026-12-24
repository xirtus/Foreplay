//! A keel-billed toucan on a mossy branch, in millimetres. It looks along +z,
//! its left is +x. Outline and colours of the bill and the bib are measured
//! from photographs in the public domain (iNaturalist, CC0).

use crate::down::{BARB, fluff};
use crate::hummingbird_inside::{self as inside, BONE, SOFT};
use crate::macaw::{branch, hash, noise, quilt, toes, top, tube, wood};
use crate::toucan_inside;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{PLAIN, corner, hair, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::Pose;
use foreplay_fauna::toucan::*;
use foreplay_fauna::wing::{Flight, Held, Wing};
use foreplay_fauna::{Feather3, Loft, Slice, coat};
use std::f32::consts::{PI, TAU};

/// `hair` gives its strands this kind.
const MOSS: u16 = 1;
const SKIN: u16 = 2;
const UPPER: u16 = 3;
const LOWER: u16 = 4;
const EYE: u16 = 5;
const FOOT: u16 = 6;
const CLAW: u16 = 7;
const BARK: u16 = 8;
const LID: u16 = 9;
/// What the opened bird leaves off.
const BARE: u16 = 10;
const PLUME: u16 = 64;

fn bill(tris: &mut Vec<Tri>, open: bool) {
    for kind in [UPPER, LOWER] {
        let at = |u: f32, v: f32| beak(kind == UPPER, u, v);
        let from = tris.len();
        sheet(tris, kind, 260, 640, |u, v| {
            let e = 0.0025;
            let mut n = (at((u + e).min(1.0), v) - at((u - e).max(0.0), v))
                .cross(at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0)))
                .normalize_or(Vec3::Z);
            let p = at(u, v);
            let mid = vec3(0.0, (ROOT.y - trail(&MOUTH, v).y) / DOT, p.z);
            if n.dot(p - mid) < 0.0 {
                n = -n;
            }
            // The colour field keeps where it lies at rest: its paint goes by that.
            let mut c = corner(p, n, p);
            c.uv = vec2(1.0 - (2.0 * u - 1.0).abs(), v);
            c
        });
        if open {
            let cut = |t: &Tri| {
                t.c.iter()
                    .all(|c| c.p.x > 0.0 && toucan_inside::window(c.uv.x, c.uv.y))
            };
            let kept = tris.split_off(from);
            tris.extend(kept.into_iter().filter(|t| !cut(t)));
        }
    }
}

pub struct Toucan {
    pub tris: Vec<Tri>,
    body: Loft,
    feathers: Vec<Feather3>,
    gaze: [Vec3; 2],
    eye: [Vec3; 2],
    /// Its eye at rest.
    mark: Vec3,
    /// Which feathers' normals are on their own upper side.
    up: Vec<bool>,
}

/// The pose of the game's bird at a place of its beat, or none.
struct Air(Option<(Flight, Pose)>);

impl Air {
    fn new(beat: Option<f32>) -> Self {
        Self(beat.map(|beat| {
            let mut flight = flight(Vec3::ZERO, 0.0, 1.0);
            (flight.beat, flight.phase, flight.bank) = (1.0, beat, 0.22);
            let pose = flight.pose();
            (flight, pose)
        }))
    }
    fn bend(&self, p: Vec3, (bones, weights): Held) -> Vec3 {
        let Some((flight, pose)) = &self.0 else {
            return p;
        };
        let mut sum = Vec3::ZERO;
        for (b, w) in bones.into_iter().zip(weights) {
            let (turn, start) = pose.joints[usize::from(b)];
            sum += (start + turn * (p * 0.001 - flight.rest[usize::from(b)])) * w * 1000.0;
        }
        sum
    }
}

/// A foot in the air: a shank, and toes that hang half closed.
fn drawn_in(tris: &mut Vec<Tri>, [hock, foot]: [Vec3; 2]) {
    tube(
        tris,
        FOOT,
        &[hock, hock.lerp(foot, 0.5), foot],
        |_| 4.2,
        24,
        40,
    );
    for (turn, long) in TOES {
        let way = vec3(turn.sin(), 0.0, -turn.cos()) * long;
        let bow = [0.0, 0.25, 0.5, 0.75, 1.0]
            .map(|t: f32| foot + way * t - Vec3::Y * 5.8 * (t * PI).sin());
        let fat = |t: f32| 3.7 * (1.0 - 0.3 * t) + 0.25 * (t * 3.0 * TAU).cos();
        tube(tris, FOOT, &bow, fat, 24, 70);
        let nail = [0.0, 0.5, 1.0].map(|t: f32| bow[4] + way * 0.30 * t - Vec3::Y * 5.0 * t * t);
        let thin = |t: f32| 2.4 * (1.0 - t).powf(0.7) + 0.1;
        tube(tris, CLAW, &nail, thin, 16, 24);
    }
}

impl Toucan {
    /// On its branch, or in the air at that place of a beat. `coat_`: 2 whole,
    /// 1 its muscles, 0 opened.
    pub fn new(beat: Option<f32>, coat_: u8, rng: &mut Rng) -> Self {
        let whole = coat_ == 2;
        let body = trunk(beat.is_some());
        let air = Air::new(beat);
        let mut tris = Vec::new();
        let spot = eye_spot(&body);
        let mark = body.at(spot.x, spot.y);
        bill(&mut tris, coat_ == 0);
        sheet(&mut tris, SKIN, 400, 700, |u, v| {
            let r = u * TAU - PI;
            let a = v * v.sqrt() * 300.0;
            let n = body.out(a.max(1.6), r);
            let d = if a < 40.0 {
                eyed(&body, a, r, mark)
            } else {
                99.0
            };
            let fold = 0.22
                * smooth(5.5, 7.0, d)
                * smooth(12.0, 9.0, d)
                * (d * 5.0 + noise(vec2(a, r * 20.0))).sin();
            let sink = -2.4 * smooth(6.4, 4.6, d) + fold - 0.5 * smooth(10.0, 13.0, d);
            let p = body.at(a, r) + n * sink;
            let mut c = corner(p, n, p);
            c.uv = vec2(a, r);
            c
        });
        let (mut eye, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let r = side * spot.y;
            let n = (body.out(spot.x, r) + Vec3::Z * 0.08).normalize();
            let at = body.at(spot.x, r) - n * (BALL - 1.6);
            (eye[i], gaze[i]) = (at, n);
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
            for (big, fat) in [(5.45, 0.62), (6.45, 0.60)] {
                let way: Vec<Vec3> = (0..=40)
                    .map(|j| {
                        let a = j as f32 / 40.0 * TAU;
                        at + (x * a.cos() + y * a.sin() * 0.95) * big
                            + n * ((BALL * BALL - big * big).max(0.0).sqrt() + 0.1)
                    })
                    .collect();
                tube(
                    &mut tris,
                    LID,
                    &way,
                    |t| fat * (1.0 + 0.10 * (t * TAU * 34.0).sin()),
                    12,
                    400,
                );
            }
        }
        let back = eye[0];
        if !whole {
            tris.retain(|t| t.kind != SKIN && t.kind != LID);
        }
        if beat.is_some() {
            for side in [1.0f32, -1.0] {
                drawn_in(&mut tris, tucked(&body, side));
            }
            // Trunk and head, by how far back they lie.
            for c in tris.iter_mut().flat_map(|t| &mut t.c) {
                let on = held(1.0 - c.p.z);
                let tip = air.bend(c.p + c.n, on);
                c.p = air.bend(c.p, on);
                c.n = (tip - c.p).normalize_or(c.n);
            }
            for i in 0..2 {
                let tip = air.bend(eye[i] + gaze[i], lone(1));
                eye[i] = air.bend(eye[i], lone(1));
                gaze[i] = (tip - eye[i]).normalize();
            }
        }
        // The branch climbs across the picture, the bird sits askew on it.
        let thick = 14.0;
        let bar = vec3(0.0, -212.0, -52.0);
        let run = vec3(0.50, -0.20, -0.84).normalize();
        let fore = run.cross(Vec3::Y).normalize();
        let fore = if fore.z < 0.0 { -fore } else { fore };
        let perched = beat.is_none();
        if perched {
            branch(&mut tris, BARK, [bar, run, fore], thick);
        }
        let mut feathers = if whole {
            dress(&body, mark, !perched)
        } else {
            Vec::new()
        };
        let (mut thighs, mut legs) = (Vec::new(), Vec::new());
        for side in [1.0f32, -1.0].into_iter().filter(|_| perched) {
            let hip = body.at(178.0, side * 2.35) - body.out(178.0, side * 2.35) * 15.0;
            let spot = bar + run * side * 22.0;
            let heel = spot + Vec3::Y * (thick + 22.0) - fore * 6.0;
            let ball = |at: Vec3, s: f32| Slice {
                at,
                up: s,
                down: s,
                wide: s,
            };
            let l = Loft::new(
                &[
                    ball(hip, 16.0),
                    ball(hip.lerp(heel, 0.5), 12.0),
                    ball(heel.lerp(hip, 0.12), 6.5),
                    ball(heel - Vec3::Y * 5.0, 3.6),
                ],
                Vec3::Z,
            );
            let sole = spot + Vec3::Y * (thick + 4.0);
            legs.push([heel, sole]);
            tube(
                &mut tris,
                if whole { FOOT } else { BARE },
                &[heel + Vec3::Y * 5.0, heel.lerp(sole, 0.5) - fore, sole],
                |t| 4.3 - 0.5 * (t * PI).sin(),
                28,
                60,
            );
            toes(
                &mut tris,
                [FOOT, CLAW],
                [bar, run, fore],
                thick,
                side,
                22.0,
                0.88,
            );
            thighs.push(l);
        }
        println!("{} feathers", feathers.len());
        let (mut kept, mut up) = (Vec::new(), Vec::new());
        let mut put = |tris: &mut Vec<Tri>, mut f: Feather3, l: &Loft, rng: &mut Rng| {
            let on = if f.kind == TAIL {
                lone(2)
            } else {
                held(f.root.x)
            };
            let first = tris.len();
            let (a, r, kind) = (f.root.x, f.root.y, f.kind);
            if matches!(kind, DOWNY | THIGH) {
                let many = (24.0 + 2.6 * f.vane.long) as usize;
                let c = dye(a + 0.6 * f.vane.long, r, kind)
                    * (0.84 + 0.30 * hash(f.seed as f32 * 0.37 % 97.0, 5.0));
                fluff(tris, &f, l, 5.0, many, |v, _| c * (0.50 + 0.52 * v), rng);
                f.rise[0] -= 0.1;
                f.rise[1] *= 0.6;
            }
            for c in tris[first..].iter_mut().flat_map(|t| &mut t.c) {
                let tip = air.bend(c.p + c.n, on);
                c.p = air.bend(c.p, on);
                c.n = (tip - c.p).normalize_or(c.n);
            }
            let rows = (f.vane.long / 3.0).clamp(6.0, 60.0) as usize;
            let mut grid = Vec::with_capacity((rows + 1) * 9);
            f.grid(l, 8, rows, |p, uv| {
                grid.push(Corner {
                    p: air.bend(p, on),
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                });
            });
            quilt(tris, grid, 8, rows, PLUME + kept.len() as u16);
            up.push(true);
            kept.push(f);
        };
        for f in feathers.drain(..) {
            put(&mut tris, f, &body, rng);
        }
        if !whole {
            tris.retain(|t| t.kind != BARE);
            toucan_inside::build(&mut tris, &body, [legs[0], legs[1]], eye, coat_ == 0);
        }
        for (i, l) in thighs.iter().enumerate().filter(|_| whole) {
            for f in coat(l, 60 + i as u64, [2.0, l.long() - 5.0], |a, r, _| {
                Some(plume(
                    vec2(a, r),
                    THIGH,
                    vane(11.0, 3.2, 0.9),
                    [0.2, 1.2],
                    1,
                ))
            }) {
                put(&mut tris, f, l, rng);
            }
        }
        for side in [1.0f32, -1.0].into_iter().filter(|_| !perched) {
            let w = Wing { arm: &ARMS, side };
            for laid in wing(side) {
                let mut f = laid.feather.clone();
                f.root = laid.root;
                let rows = (f.vane.long / 3.0).clamp(6.0, 60.0) as usize;
                let (x, far) = (laid.root.x, f.kind == HAND_QUILL);
                let grid = laid.grid(&w, 8, rows);
                up.push(top([0, 8, 9 * rows].map(|k| grid[k].0), Vec3::Y));
                let grid = grid
                    .into_iter()
                    .map(|(p, uv)| Corner {
                        p: air.bend(
                            p,
                            if far {
                                w.quill(x, uv.y / f.vane.long)
                            } else {
                                w.held(x)
                            },
                        ),
                        n: Vec3::ZERO,
                        colour: Vec3::ZERO,
                        uv,
                    })
                    .collect();
                quilt(&mut tris, grid, 8, rows, PLUME + kept.len() as u16);
                kept.push(f);
            }
        }
        if perched {
            moss(&mut tris, [bar, run, fore], thick, rng);
        }
        Self {
            tris,
            body,
            feathers: kept,
            gaze,
            eye,
            mark: back,
            up,
        }
    }

    pub fn place(&self, a: f32, r: f32) -> Vec3 {
        self.body.at(a, r)
    }

    pub fn matter(&self, kind: u16, c: &Corner, front: bool, fine: f32) -> Option<Matter> {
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
            let own = 0.85 + 0.3 * hash(f.seed as f32 * 0.37 % 97.0, 5.0);
            let open = f.kind >= HAND_QUILL;
            let mut colour = if open {
                let below = front == self.up[usize::from(kind - PLUME)];
                tint(f, b.u, b.v, below) * b.shade
            } else {
                dye(f.root.x + 0.6 * f.vane.long, f.root.y, f.kind) * b.shade * own
            };
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let shiny = open || matches!(f.kind, QUILL | TAIL | COVERT | MANTLE);
            if shiny && !open {
                // A breath of blue and green in the black.
                colour += vec3(0.0005, 0.0035, 0.0040) * own;
            }
            let rough = match (shiny, b.shaft > 0.0) {
                _ if f.kind == UPPER_COVERT || f.kind == LINING => 0.60,
                (true, true) => 0.32,
                (true, false) => 0.42,
                _ => 0.7,
            };
            return make(
                colour,
                colour * 0.4,
                rough,
                match f.kind {
                    UPPER_COVERT | LINING => 0.018,
                    _ if shiny => 0.040,
                    _ => 0.012,
                },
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
            SKIN => {
                let (a, r) = (c.uv.x, c.uv.y);
                let d = if a < 40.0 {
                    (c.colour - self.mark).with_x(0.0).length()
                } else {
                    99.0
                };
                if d > 12.5 {
                    return plain(dye(a, r, DOWNY) * 0.7, 0.8, 0.01, c.n);
                }
                let g = noise(vec2(a * 5.0, r * 90.0));
                let lime =
                    vec3(0.23, 0.50, 0.045).lerp(vec3(0.44, 0.62, 0.050), smooth(8.0, 12.0, d));
                let n = c.n + vec3(g, noise(vec2(a * 6.0, r * 110.0 + 9.0)), g) * 0.12;
                make(
                    lime * (0.94 + 0.10 * g),
                    lime * 0.15,
                    0.45,
                    0.035,
                    n.normalize(),
                )
            }
            LID => {
                let bead = (c.uv.y * 3.4).sin();
                plain(
                    vec3(0.34, 0.60, 0.13) * (0.85 + 0.15 * bead),
                    0.42,
                    0.04,
                    c.n,
                )
            }
            UPPER | LOWER => {
                let q = dot(c.colour);
                let colour = horn(q, kind == UPPER, c.uv.x);
                let p = vec2(c.colour.y, c.colour.z);
                // Fine growth lines along it, scratches and dents.
                let run =
                    noise(vec2(p.x * 3.6, p.y * 0.16)) + 0.5 * noise(vec2(p.x * 9.0, p.y * 0.3));
                let dent = noise(p * 0.45) + 0.5 * noise(p * 1.1 + 3.0);
                let worn = smooth(860.0, 960.0, q.x);
                let pit = smooth(0.70, 0.95, noise(p * 1.3 + 8.0)) * (0.10 + 0.50 * worn);
                let n = c.n
                    + vec3(0.0, run * 0.020 + dent * 0.030, dent * 0.022)
                    + Vec3::splat(pit * 0.05);
                let colour = colour.lerp(vec3(0.45, 0.40, 0.36), 0.35 * pit);
                make(
                    colour,
                    colour * 0.12,
                    0.23 + 0.05 * dent + 0.12 * worn,
                    0.046,
                    n.normalize(),
                )
            }
            FOOT => {
                let (u, s) = (c.uv.x * TAU, c.uv.y);
                let plate = (s / 2.6).fract();
                let front = smooth(-0.1, 0.4, c.n.y);
                let seam = smooth(0.0, 0.14, plate) * smooth(1.0, 0.86, plate);
                let bead = noise(vec2(u * 3.2, s * 1.4));
                let h = seam * front + smooth(0.0, 0.5, bead.abs()) * (1.0 - front);
                let blue = vec3(0.075, 0.190, 0.320) * (0.92 + 0.16 * bead);
                let tilt = (0.5 - plate) * 0.7 * front;
                plain(
                    vec3(0.020, 0.045, 0.080).lerp(blue, h),
                    0.45,
                    0.04,
                    (c.n + vec3(0.0, tilt, tilt * 0.4) + Vec3::splat(bead * 0.05)).normalize(),
                )
            }
            CLAW => plain(Vec3::splat(0.020), 0.28, 0.05, c.n),
            BARK => {
                let (mut colour, n) = wood(c, 0.30);
                // Pale lichen in crusts.
                let p = c.uv * vec2(0.10, 0.055);
                let crust = noise(p + 40.0) + 0.5 * noise(p * 2.3) + 0.3 * noise(p * 7.0);
                let on = smooth(0.50, 0.60, crust);
                colour = colour.lerp(
                    vec3(0.36, 0.42, 0.38) * (0.8 + 0.3 * noise(c.uv * 1.7)),
                    on * 0.85,
                );
                plain(colour, 0.85, 0.02, n)
            }
            _ if kind % 32 == EYE => {
                let i = usize::from(kind / 32);
                let d = (c.p - self.eye[i]) / BALL;
                let rho = d.cross(self.gaze[i]).length() / 0.74;
                let turn = d.dot(self.gaze[i].cross(Vec3::Y).normalize()).atan2(d.y);
                // Dark brown, a thread paler at the rim.
                let line = 0.7 + 0.5 * noise(vec2(turn * 22.0, rho * 3.0));
                let colour = Vec3::splat(0.0025)
                    .lerp(vec3(0.050, 0.020, 0.009) * line, smooth(0.50, 0.56, rho))
                    .lerp(Vec3::splat(0.006), smooth(0.92, 1.0, rho));
                plain(colour, 0.05, 0.036, d)
            }
            _ => {
                debug_assert_eq!(kind, PLAIN);
                plain(c.colour, 0.6, 0.04, c.n)
            }
        }
    }
}

/// Tufts of moss along the top of the branch.
fn moss(tris: &mut Vec<Tri>, [bar, run, fore]: [Vec3; 3], thick: f32, rng: &mut Rng) {
    let up = fore.cross(run).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    for _ in 0..90_000 {
        let (x, a) = ((rng.next() - 0.5) * 700.0, (rng.next() - 0.5) * 3.6);
        let q = vec2(x * 0.022, a * 0.9);
        let thickly = noise(q + 30.0) + 0.5 * noise(q * 2.7) + 0.25 * a.cos();
        if thickly < 0.25 + 0.3 * rng.next() || (x.abs() < 38.0 && a.abs() < 1.9) {
            continue;
        }
        let n = up * a.cos() + fore * a.sin();
        let sag = 0.00016 * x * x;
        let root = bar + run * x - up * sag
            + fore * 0.0003 * x * x
            + n * (thick * (1.0 - 0.0007 * x) - 1.6);
        let stray = vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5);
        let long = (2.0 + 4.0 * rng.next()) * (0.6 + 0.8 * thickly);
        let g = 0.7 + 0.6 * rng.next();
        hair(
            tris,
            root,
            (n + stray * 1.3).normalize() * long,
            stray * 1.5 + Vec3::Y * -0.8,
            0.16,
            [vec3(0.030, 0.050, 0.010) * g, vec3(0.150, 0.230, 0.030) * g],
            rng,
        );
    }
}
