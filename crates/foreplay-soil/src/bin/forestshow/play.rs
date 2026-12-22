// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What happens in the film. Every frame follows from its shot and time alone.
use crate::gear::{self, Hands, SKIN, STEEL, WOOD, put};
use bevy_math::{Mat3, Mat4, Vec3};
use foreplay_lattice::util::Rng;
use foreplay_soil::render::Shot;
use foreplay_soil::shapes::{Kind, Mesh};
use foreplay_soil::{Floor, Handful, Mulch, Piece, Shapes, Soil, Spoil, Window, scatter};
use std::cell::RefCell;

/// Name and length in seconds.
pub const SHOTS: [(&str, f32); 5] = [
    ("glide", 5.0),
    ("close", 4.0),
    ("dig", 8.25),
    ("wall", 4.0),
    ("mulch", 7.0),
];
/// Shots in which more than the camera moves.
pub const MOVES: [&str; 2] = ["dig", "mulch"];
const WOODS: usize = 0;
const PIT: usize = 1;
const BITES: usize = 3;
/// Seconds from one bite to the next.
const BITE: f32 = 2.1;
/// Floors a bite makes: the hole, then the heap growing in steps.
const STEPS: usize = 4;
/// Middle of the pit, and of the heap.
const AT: (f32, f32) = (-0.80, 0.70);
const HEAP: f32 = 0.60;
const DEPTH: f32 = 0.20;

pub struct Moment {
    pub place: usize,
    pub floor: usize,
    pub shot: Shot,
    pub loose: Vec<Piece>,
    pub movers: Vec<(Kind, Mesh, Piece)>,
}

/// Something that leaves the hand or the blade.
struct Drop {
    piece: Piece,
    /// When it lets go, and until then what carries it.
    start: f32,
    push: Vec3,
    turn: Vec3,
    leaf: bool,
    /// Height it comes to rest at, and when it is taken away (the heap has grown over it).
    rest: f32,
    end: f32,
}

pub struct Film {
    pub shapes: Shapes,
    soil: [Soil; 2],
    floors: [Vec<Floor>; 2],
    bed: (f32, f32, f32),
    mulch: [Vec<Piece>; 2],
    /// The leaves in the left and right hand, and those that come loose between them.
    grab: [Handful; 3],
    clumps: Vec<Vec<Drop>>,
    crumbs: Vec<Drop>,
    spade: [Mesh; 2],
    hands: RefCell<Hands>,
}

fn ease(a: f32, b: f32, t: f32) -> f32 {
    let u = ((t - a) / (b - a)).clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn matrix(p: &Piece) -> Mat4 {
    let [a, b, c] = p.m;
    Mat4::from_cols_array_2d(&[a, b, c, [0.0, 0.0, 0.0, 1.0]]).transpose()
}
fn moved(p: &Piece, by: Mat4) -> Piece {
    let m = by * matrix(p);
    Piece {
        m: [0, 1, 2].map(|r| m.row(r).to_array()),
        ..*p
    }
}
fn ball(r: &mut Rng) -> Vec3 {
    let d = r.dir();
    Vec3::new(d.x, d.y, d.z) * r.f().cbrt()
}
fn chunk(r: &mut Rng, set: &std::ops::Range<u32>, at: Vec3, size: f32, a: f32, sat: f32) -> Piece {
    let d = r.dir();
    let turn = Mat3::from_axis_angle(Vec3::new(d.x, d.y, d.z), r.f() * std::f32::consts::TAU);
    let m =
        Mat4::from_translation(at) * Mat4::from_mat3(turn) * Mat4::from_scale(Vec3::splat(size));
    Piece {
        m: [0, 1, 2].map(|k| m.row(k).to_array()),
        proto: set.start + r.u() % (set.end - set.start),
        seed: r.u(),
        a,
        sat,
    }
}

impl Drop {
    /// Where it is at `t`, let go from `from` (what carried it, at the moment it let go).
    fn at(&self, t: f32, from: Mat4) -> Option<Piece> {
        let s = t - self.start;
        if s < 0.0 || t > self.end {
            return None;
        }
        let first = moved(&self.piece, from);
        let p0 = Vec3::from(first.at());
        let g = 9.81;
        // air holds a leaf back at once and a clod hardly at all
        let fast = if self.leaf { 0.85 } else { 14.0 };
        let fall = |s: f32| {
            let k = g / fast;
            let slow = (1.0 - (-k * s).exp()) / k;
            let sway = if self.leaf {
                let w = 7.0 + self.turn.x;
                let a = 0.022 * (1.0 - (-3.0 * s).exp());
                Vec3::new((w * s).sin() * a, 0.0, (w * 0.8 * s).cos() * a - a)
            } else {
                Vec3::ZERO
            };
            p0 + self.push * slow - Vec3::Y * (fast * (s - slow)) + sway
        };
        // it stops where it meets the ground
        let mut stop = s;
        if fall(s).y < self.rest {
            let (mut lo, mut hi) = (0.0, s);
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                if fall(mid).y < self.rest {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            stop = lo;
        }
        let p = fall(stop);
        let mut spin = Mat4::from_mat3(Mat3::from_axis_angle(
            self.turn.normalize_or(Vec3::Y),
            self.turn.length() * stop,
        ));
        if self.leaf && stop < s {
            // a leaf that has landed lies down flat
            let up = (spin * matrix(&first)).transform_vector3(Vec3::Y);
            let up = up.normalize_or(Vec3::Y);
            let flat = if up.y < 0.0 { -Vec3::Y } else { Vec3::Y };
            let axis = up.cross(flat);
            let all = axis.length().atan2(up.dot(flat)) * 0.85;
            let k = ((s - stop) / 0.12).min(1.0);
            spin =
                Mat4::from_mat3(Mat3::from_axis_angle(axis.normalize_or(Vec3::X), all * k)) * spin;
        }
        let by = Mat4::from_translation(p) * spin * Mat4::from_translation(-p0);
        Some(moved(&first, by))
    }
}

/// Middle of bite `n`.
fn bite_at(n: usize) -> (f32, f32) {
    (AT.0 - 0.16 + 0.16 * n as f32, AT.1)
}
fn heap_at(n: usize) -> (f32, f32) {
    (AT.0 - 0.06 + 0.07 * n as f32, AT.1 + HEAP)
}

/// The blade during bite `n`, `t` seconds in: tip, how far the shaft leans, how far it rolls.
fn blade(n: usize, t: f32, rim: f32) -> Mat4 {
    let (x, z) = bite_at(n);
    let (hx, hz) = heap_at(n);
    // the blade enters on the near side of the bite and brings what lies beyond it
    let cut = Vec3::new(x + 0.085, rim, z);
    let over = Vec3::new(hx - 0.02, rim + 0.27, hz - 0.03);
    let feet = Vec3::new(AT.0 + 1.0, rim, AT.1 + 0.12);
    let away = cut + Vec3::new(0.10, 0.20, 0.03);
    let down = ease(0.0, 0.28, t);
    let push = ease(0.30, 0.62, t);
    let lever = ease(0.64, 0.90, t);
    let swing = ease(0.90, 1.42, t);
    let dump = ease(1.42, 1.68, t);
    let back = ease(1.74, BITE, t);
    let next = {
        let (x, _) = bite_at(n + 1);
        Vec3::new(x + 0.185, rim + 0.20, z + 0.03)
    };
    let mut tip = away.lerp(cut + Vec3::Y * 0.01, down) - Vec3::Y * (DEPTH * 0.95 * push);
    tip += Vec3::new(-0.035, 0.06, 0.0) * lever;
    tip = tip.lerp(over, swing) + Vec3::Y * (0.12 * (swing * std::f32::consts::PI).sin());
    tip = tip.lerp(next, back) + Vec3::Y * (0.10 * (back * std::f32::consts::PI).sin());
    let lean = mix(mix(0.16, 0.52, lever), 1.22, swing);
    let lean = mix(lean + 0.10 * dump, 0.16, back);
    let roll = -2.0 * dump * (1.0 - back);
    let d = (feet - tip).with_y(0.0).normalize_or(Vec3::X);
    // shaft up and toward the digger, hollow of the blade away from them
    let y = Vec3::Y * lean.cos() + d * lean.sin();
    let z = -d * lean.cos() + Vec3::Y * lean.sin();
    let m = Mat3::from_cols(y.cross(z), y, z);
    // it turns over about the shaft
    Mat4::from_translation(tip) * Mat4::from_mat3(m) * Mat4::from_rotation_y(roll)
}

impl Film {
    pub fn new() -> Film {
        let shapes = Shapes::grow(5);
        let woods = Soil::forest(600, 0.01, 11, true);
        let at = (-0.75f32, 0.62f32);
        let bed = (at.0 + 0.55, at.1 - 0.62);
        let w0 = Window {
            x: at.0 + 0.1,
            z: at.1 - 0.3,
            half: 1.45,
        };
        let mut mulch = Mulch::lay(&shapes, bed, 0.26, 0.09, 0.8, 3, |x, z| woods.height(x, z));
        let top = mulch
            .top(bed.0, bed.1)
            .unwrap_or(woods.height(bed.0, bed.1));
        let bed = (bed.0, top, bed.1);
        let before = mulch.pieces(&shapes);
        let all = mulch.pull(bed.0, bed.2, 0.085, 90);
        let after = mulch.pieces(&shapes);
        let mut r = Rng(77);
        let mut grab: [Handful; 3] = Default::default();
        for s in &all.sheets {
            let x = s.piece.at()[0] - bed.0 + 0.02 * r.s();
            // the most rotten leaves of the middle hold on to neither side
            let k = if x.abs() < 0.022 && r.f() < 0.55 {
                2
            } else if x < 0.0 {
                0
            } else {
                1
            };
            grab[k].sheets.push(*s);
        }

        // the pit, bite by bite
        let w1 = Window {
            x: AT.0,
            z: AT.1 + 0.62,
            half: 1.75,
        };
        let mut soil = woods.clone();
        let rim = soil.height(AT.0, AT.1);
        let mut states = vec![soil.clone()];
        let mut loads = Vec::new();
        for n in 0..BITES {
            let (x, z) = bite_at(n);
            let got = soil.dig(x, z, 0.115, DEPTH);
            states.push(soil.clone());
            let part = Spoil {
                kg: got.kg.map(|q| q / (STEPS - 1) as f32),
            };
            for k in 0..STEPS - 1 {
                let (hx, hz) = heap_at(n);
                let (ax, az) = [(-0.05, 0.02), (0.05, -0.03), (0.0, 0.04)][k % 3];
                soil.spill(hx + ax, hz + az, 0.13, &part);
                states.push(soil.clone());
            }
            loads.push(got);
        }
        // and the finished one, longer and deeper, with its heap
        let mut deep = woods.clone();
        let mut spoil = Spoil::default();
        for s in 0..15 {
            spoil.add(&deep.dig(AT.0 - 0.35 + s as f32 * 0.05, AT.1, 0.13, 0.42));
        }
        for q in spoil.kg.iter_mut() {
            *q /= 9.0;
        }
        for s in 0..9 {
            let x = AT.0 - 0.48 + s as f32 * 0.12;
            deep.spill(x, AT.1 + 0.70 + 0.04 * ((s * 7) % 3) as f32, 0.13, &spoil);
        }
        states.push(deep);
        let shapes_ref = &shapes;
        let pit: Vec<Floor> = std::thread::scope(|sc| {
            let jobs: Vec<_> = states
                .iter()
                .map(|s| sc.spawn(move || scatter(s, shapes_ref, w1, 7)))
                .collect();
            jobs.into_iter().map(|j| j.join().expect("floor")).collect()
        });

        // what each bite lifts: the old surface over the bite, and clods below it
        let clumps = (0..BITES)
            .map(|n| {
                let (x, z) = bite_at(n);
                let lift = blade(n, 0.66, rim);
                let to_blade = lift.inverse();
                let ground = &states[1 + n * STEPS + STEPS - 1];
                let mut r = Rng(900 + n as u32);
                let mut out = Vec::new();
                let mut add = |r: &mut Rng, piece: Piece, leaf: bool| {
                    let p = Vec3::from(piece.at());
                    // the far edge of the load slides off first
                    let start = 1.47 + 0.20 * r.f() + 0.04 * (1.0 - p.y / 0.25);
                    let fly = blade(n, start, rim).transform_point3(p);
                    let push = Vec3::new(-0.10, -0.2, 0.10) + ball(r) * 0.32;
                    let to = fly + push * 0.2;
                    let rest = ground.height(to.x, to.z) + 0.004;
                    let turn = ball(r) * if leaf { 9.0 } else { 13.0 };
                    out.push(Drop {
                        piece,
                        start,
                        push,
                        turn,
                        leaf,
                        rest,
                        end: if leaf { 2.35 } else { 2.05 },
                    });
                };
                for p in &pit[n * STEPS].pieces {
                    let q = Vec3::from(p.at());
                    let d = (q.x - x).hypot(q.z - z);
                    let local = to_blade.transform_point3(q);
                    if d > 0.098 || local.z < 0.004 || local.x.abs() > 0.10 || q.y < rim - 0.09 {
                        continue;
                    }
                    let kind = shapes.all[p.proto as usize].kind;
                    if kind == Kind::Twig && matrix(p).x_axis.length() > 0.12 {
                        continue;
                    }
                    let leaf = matches!(kind, Kind::Leaf | Kind::Green | Kind::Moss);
                    add(&mut r, moved(p, to_blade), leaf);
                }
                let share = loads[n].kg;
                let sum: f32 = share[2] + share[3] + share[4];
                for k in 0..520 {
                    let b = ball(&mut r);
                    let size = if k < 60 {
                        0.020 + 0.014 * r.f()
                    } else {
                        0.003 + 0.012 * r.f() * r.f()
                    };
                    // big ones inside, small ones on the skin of the lump
                    let b = if k < 60 {
                        b * 0.72
                    } else {
                        b.normalize_or(Vec3::Y) * (0.80 + 0.2 * r.f())
                    };
                    let at = Vec3::new(
                        b.x * 0.086,
                        0.105 + b.y * 0.100,
                        (0.082 + b.z * 0.080).max(0.006),
                    );
                    let up = (at.y / 0.21).clamp(0.0, 1.0);
                    let layer = if up > 1.0 - share[2] / sum { 2.1 } else { 3.0 } + 0.25 * r.s();
                    let c = chunk(&mut r, &shapes.clods, at, size, layer.clamp(2.0, 4.0), 0.45);
                    add(&mut r, c, false);
                }
                out
            })
            .collect();

        // crumbs and scraps shaken out of the mulch
        let mut crumbs = Vec::new();
        for k in 0..420 {
            let start = if k < 200 {
                1.35 + 1.6 * r.f()
            } else {
                2.75 + 2.0 * r.f() * r.f()
            };
            let y = bed.1 + 0.16 * ease(1.45, 2.7, start) - 0.03 + 0.05 * r.s();
            let wide = if k < 200 { 0.09 } else { 0.05 };
            let at = Vec3::new(bed.0 + wide * r.s(), y, bed.2 + 0.075 * r.s());
            let leaf = k % 4 == 0;
            let (set, size) = if leaf {
                (&shapes.scraps, 0.012 + 0.016 * r.f())
            } else {
                (&shapes.clods, 0.0012 + 0.0030 * r.f() * r.f())
            };
            let a = if leaf { 0.75 + 0.25 * r.f() } else { 2.0 };
            let piece = chunk(&mut r, set, at, size, a, 0.5);
            let rest = woods.height(at.x, at.z).max(bed.1 - 0.045 + 0.02 * r.s());
            crumbs.push(Drop {
                piece,
                start,
                push: ball(&mut r) * 0.12,
                turn: ball(&mut r) * 10.0,
                leaf,
                rest,
                end: f32::INFINITY,
            });
        }
        let moss = scatter(&woods, &shapes, w0, 7);
        Film {
            shapes,
            soil: [woods.clone(), woods],
            floors: [vec![moss], pit],
            bed,
            mulch: [before, after],
            grab,
            clumps,
            crumbs,
            spade: gear::spade(),
            hands: RefCell::new(Hands::new()),
        }
    }

    pub fn floor(&self, place: usize, n: usize) -> &Floor {
        &self.floors[place][n]
    }
    pub fn most_pieces(&self) -> usize {
        let most = self.floors.iter().flatten().map(|f| f.pieces.len()).max();
        most.unwrap_or(0) + 30_000
    }

    pub fn at(&self, shot: usize, t: f32) -> Moment {
        let len = SHOTS[shot].1;
        let u = t / len;
        let base = Shot {
            fov: 40.0,
            sun: [-0.50, 0.62, -0.55],
            sun_strength: 5.2,
            sun_colour: [1.0, 0.92, 0.80],
            sky_colour: [0.80, 0.88, 0.94],
            exposure: 1.15,
            canopy: 0.42,
            time: t,
            ..Default::default()
        };
        let (x, z) = (-0.75f32, 0.62f32);
        let y = self.soil[WOODS].height(x, z);
        let still = |shot: Shot| Moment {
            place: WOODS,
            floor: 0,
            shot,
            loose: self.mulch[0].clone(),
            movers: Vec::new(),
        };
        match SHOTS[shot].0 {
            "glide" => still(Shot {
                eye: [
                    x - 0.38 + 0.62 * u,
                    y + 0.52 - 0.10 * u,
                    z + 0.62 - 0.16 * u,
                ],
                target: [x - 0.30 + 0.62 * u, y, z - 0.10 - 0.16 * u],
                ..base
            }),
            "close" => still(Shot {
                eye: [
                    x + 0.20 - 0.14 * u,
                    y + 0.19 - 0.055 * u,
                    z + 0.36 - 0.17 * u,
                ],
                target: [x + 0.03 - 0.05 * u, y + 0.015, z + 0.02 - 0.06 * u],
                fov: 34.0,
                ..base
            }),
            // at four fifths of the pace it is written in
            "dig" => self.dig(t * 0.8, base),
            "wall" => {
                let rim = self.soil[PIT].height(AT.0, AT.1);
                let k = ease(-0.2, 1.1, u);
                Moment {
                    place: PIT,
                    floor: self.floors[PIT].len() - 1,
                    shot: Shot {
                        eye: [
                            AT.0 - 0.30 + 0.42 * k,
                            rim + 0.40 - 0.22 * k,
                            AT.1 - 0.56 + 0.26 * k,
                        ],
                        target: [AT.0 - 0.12 + 0.16 * k, rim - 0.13, AT.1 + 0.10],
                        fov: 45.0,
                        sun: [-0.35, 0.80, -0.50],
                        sun_strength: 4.4,
                        canopy: 1.0,
                        ..base
                    },
                    loose: Vec::new(),
                    movers: Vec::new(),
                }
            }
            _ => self.pull(t, base),
        }
    }

    fn dig(&self, t: f32, base: Shot) -> Moment {
        let rim = self.soil[PIT].height(AT.0, AT.1);
        let n = ((t / BITE) as usize).min(BITES - 1);
        let s = t - n as f32 * BITE;
        let mut loose = Vec::new();
        for (k, clump) in self.clumps.iter().enumerate().take(n + 1) {
            let s = t - k as f32 * BITE;
            if s < 0.66 {
                continue;
            }
            let now = blade(k, s, rim);
            for d in clump {
                if s < d.start {
                    loose.push(moved(&d.piece, now));
                } else if s < d.end {
                    loose.extend(d.at(s, blade(k, d.start, rim)));
                }
            }
        }
        let step = [0.66, 1.76, 1.86, 1.96].iter().filter(|a| s >= **a).count();
        let at = blade(n, s.min(BITE), rim);
        // after the last bite the spade leaves the picture
        let gone = ease(BITES as f32 * BITE - 0.35, BITES as f32 * BITE + 0.25, t);
        let at = Mat4::from_translation(Vec3::new(0.9, 0.5, 0.0) * gone) * at;
        let mut movers = vec![
            (Kind::Gear, self.spade[0].clone(), put(0, at, STEEL)),
            (Kind::Gear, self.spade[1].clone(), put(0, at, WOOD)),
        ];
        // one hand low on the shaft, one on the grip
        let mut hands = self.hands.borrow_mut();
        let dir = |v: Vec3| at.transform_vector3(v).normalize_or(Vec3::Y);
        for (k, (along, face, fingers)) in [
            (0.94, Vec3::NEG_Y, Vec3::Z),
            (
                0.56,
                Vec3::new(0.35, 0.0, 0.94),
                Vec3::new(0.93, 0.15, -0.35),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let p = at.transform_point3(Vec3::new(0.0, along, 0.004));
            let h = &mut hands.hand[k];
            h.place(p, dir(face), dir(fingers), 0.034);
            h.spread = 0.05;
            h.thumb = 0.75;
            h.curl = [0.74, 0.74, 0.74, 0.76, 0.62];
            h.goal = h.curl;
            h.update(0.0, 1.0);
            let side = if k == 0 { 0.16 } else { -0.20 };
            hands.elbow[k] = p + Vec3::new(0.34, 0.20 - 0.10 * k as f32, side);
        }
        movers.extend(self.skin(&hands));
        let u = t / 6.6;
        Moment {
            place: PIT,
            floor: n * STEPS + step,
            shot: Shot {
                eye: [
                    AT.0 - 0.58 + 0.14 * u,
                    rim + 1.08 - 0.06 * u,
                    AT.1 - 0.66 + 0.06 * u,
                ],
                target: [AT.0 + 0.03, rim + 0.04, AT.1 + 0.26],
                fov: 40.0,
                sun: [-0.62, 0.62, -0.10],
                sun_strength: 4.0,
                canopy: 0.85,
                ..base
            },
            loose,
            movers,
        }
    }

    fn skin(&self, hands: &Hands) -> Vec<(Kind, Mesh, Piece)> {
        hands
            .meshes()
            .into_iter()
            .map(|m| (Kind::Gear, m, put(0, Mat4::IDENTITY, SKIN)))
            .collect()
    }

    fn pull(&self, t: f32, base: Shot) -> Moment {
        let bed = Vec3::new(self.bed.0, self.bed.1, self.bed.2);
        let reach = ease(0.0, 1.0, t);
        let close = ease(0.95, 1.4, t);
        let lift = ease(1.4, 2.7, t);
        let apart = ease(2.7, 4.5, t);
        // hands are never quite still
        let sway = Vec3::new((t * 1.7).sin(), (t * 2.3 + 1.0).sin(), (t * 1.3).cos()) * 0.0022;
        let height = 0.17 * lift;
        // what one side does: 0 left, 1 right
        let side = |k: usize| {
            let s = if k == 0 { -1.0 } else { 1.0 };
            let grip = bed + Vec3::new(0.0, height, 0.0);
            Mat4::from_translation(grip + Vec3::new(s * 0.105, 0.015, 0.0) * apart + sway * s)
                * Mat4::from_rotation_z(-s * 0.55 * apart)
                * Mat4::from_rotation_y(s * 0.20 * apart)
                * Mat4::from_translation(-grip)
        };
        let started = t > 1.4;
        let mut loose = self.mulch[usize::from(started)].clone();
        if started {
            let sag = 0.62 * lift;
            for k in 0..2 {
                let by = side(k);
                let g = self.grab[k].draped(bed.x, bed.z, height, sag);
                loose.extend(g.iter().map(|p| moved(p, by)));
            }
            // the middle: torn loose one leaf after the other as the halves part
            let g = self.grab[2].draped(bed.x, bed.z, height, sag);
            let mut r = Rng(4242);
            for p in &g {
                let start = 2.95 + 1.5 * r.f();
                let k = usize::from(r.f() < 0.5);
                let push = ball(&mut r) * 0.10;
                let turn = ball(&mut r) * 5.0 + Vec3::X * 2.0;
                let rest = bed.y - 0.03 + 0.02 * r.s();
                if t < start {
                    loose.push(moved(p, side(k)));
                    continue;
                }
                let d = Drop {
                    piece: *p,
                    start,
                    push,
                    turn,
                    leaf: true,
                    rest,
                    end: f32::INFINITY,
                };
                let was = ease(2.7, 4.5, start);
                let s = if k == 0 { -1.0 } else { 1.0 };
                let from = Mat4::from_translation(Vec3::new(s * 0.07 * was, 0.0, 0.0));
                loose.extend(d.at(t, from));
            }
            loose.extend(self.crumbs.iter().filter_map(|d| d.at(t, Mat4::IDENTITY)));
        }
        let mut hands = self.hands.borrow_mut();
        for k in 0..2 {
            // hand 0 is the right one, side 1
            let s = if k == 0 { 1.0 } else { -1.0 };
            let by = side(1 - k);
            let away = 1.0 - reach;
            let p = bed
                + Vec3::new(
                    s * mix(0.085, 0.062, close),
                    height - 0.022 - 0.020 * lift,
                    0.012,
                );
            let up = 0.45 * lift;
            let face = Vec3::new(-s * (1.0 - 0.3 * up), 1.1 * up - 0.15, -0.12);
            let fingers = Vec3::new(-s * 0.12, mix(-0.62, -0.10, lift), -0.80);
            let h = &mut hands.hand[k];
            let q = by.transform_point3(p) + Vec3::new(s * 0.16, 0.24, 0.30) * away;
            h.place(
                q,
                by.transform_vector3(face),
                by.transform_vector3(fingers),
                0.026,
            );
            h.spread = mix(0.45, 0.16, close);
            h.thumb = mix(0.15, 0.55, close);
            let c = |a: f32, b: f32| mix(a, b, close);
            h.curl = [
                c(0.16, 0.42),
                c(0.15, 0.46),
                c(0.17, 0.50),
                c(0.22, 0.52),
                c(0.10, 0.34),
            ];
            h.goal = h.curl;
            h.update(0.0, 1.0);
            let wrist = h.pos;
            hands.elbow[k] = wrist + Vec3::new(s * 0.13, 0.05, 0.36);
        }
        let movers = self.skin(&hands);
        let back = ease(4.6, 7.2, t);
        Moment {
            place: WOODS,
            floor: 0,
            shot: Shot {
                eye: [
                    bed.x + 0.10 - 0.05 * back,
                    bed.y + 0.50 + 0.08 * back,
                    bed.z + 0.50 + 0.12 * back,
                ],
                target: [
                    bed.x,
                    bed.y + 0.01 + 0.07 * lift - 0.03 * back,
                    bed.z - 0.02,
                ],
                fov: 38.0,
                sun: [-0.45, 0.70, 0.42],
                canopy: 0.72,
                sun_strength: 4.0,
                ..base
            },
            loose,
            movers,
        }
    }
}
