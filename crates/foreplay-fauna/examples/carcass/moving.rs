//! A few seconds of two lionesses at a zebra: one hauls and shakes at the edge
//! of the skin until a piece gives, and chews it; the other eats at the rump.
//!
//! Hairs are grown once and then go with the skin they stand on, so that none
//! jumps from one picture to the next.

use crate::beast::{self, Beast};
use crate::macaw::noise;
use crate::trace::{Corner, Lens, Rng, Scene, Tri};
use crate::{save, scene, smooth};
use bevy_math::{IVec3, Mat3, Quat, Vec3, vec2};
use foreplay_fauna::{Intent, Pose, Walker};
use foreplay_fauna::{Body, Plan, bone};
use std::collections::HashMap;

/// All that moves in one picture, in parts that can be sorted side by side.
type Parts = Vec<Vec<Tri>>;

/// Steps in a second, and pictures in one.
const STEPS: usize = 240;
const FPS: usize = 24;
/// When the piece of skin comes off.
const GIVES: f32 = 2.7;
const LONG: f32 = 5.0;

/// Where teeth hold the skin, and the way to its back.
pub struct Rip {
    pub held: Vec3,
    pub back: Vec3,
}

/// A place on a skin: where, and which way it faces and lies.
fn frame(v: (Vec3, Vec3, Vec3)) -> (Vec3, Mat3) {
    let n = v.1.normalize_or(Vec3::Y);
    let t = (v.2 - n * v.2.dot(n)).normalize_or(n.any_orthonormal_vector());
    (v.0, Mat3::from_cols(t, n, t.cross(n)))
}

pub type Skin = Vec<(Vec3, Vec3, Vec3)>;

/// Skin that a bent neck folds inside out, laid in a soft fold instead: there it
/// follows the smoothed shape of the bent body, with the fine shape it has at
/// rest on top. The same places in all pictures, so that nothing jumps.
struct Folds {
    /// Who lies next to whom, from `first[i]` to `first[i + 1]`.
    next: Vec<u32>,
    first: Vec<u32>,
    faces: Vec<[u32; 3]>,
    /// How much of each corner is laid so, and its place on the smooth shape.
    much: Vec<f32>,
    own: Vec<[Vec3; 3]>,
}

impl Folds {
    fn new(body: &Body, bent: &[Skin]) -> Self {
        let n = body.vertices.len();
        let faces: Vec<[u32; 3]> = body.indices.chunks(3).map(|t| [t[0], t[1], t[2]]).collect();
        let mut near = vec![Vec::new(); n];
        for t in &faces {
            for k in 0..3 {
                for j in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                    if !near[t[k] as usize].contains(&j) {
                        near[t[k] as usize].push(j);
                    }
                }
            }
        }
        let rest: Skin = body.vertices.iter().map(|v| (v.pos, v.normal, v.normal.any_orthonormal_vector())).collect();
        let turned = |s: &Skin, t: &[u32; 3]| {
            let [a, b, c] = t.map(|i| s[i as usize]);
            (b.0 - a.0).cross(c.0 - a.0).dot(a.1 + b.1 + c.1)
        };
        let ball = |k: usize| body.eyes.iter().any(|e| e.indices.contains(&(3 * k)));
        let mut much = vec![0.0f32; n];
        let mut found = 0;
        for (k, t) in faces.iter().enumerate() {
            let side = turned(&rest, t).signum();
            if !ball(k) && bent.iter().any(|s| turned(s, t) * side < 0.0) {
                found += 1;
                t.iter().for_each(|&i| much[i as usize] = 1.0);
            }
        }
        println!("{found} of {} faces fold over", faces.len());
        // Wide round them, and less and less.
        for step in 0..12 {
            let old = much.clone();
            for i in 0..n {
                let most = near[i].iter().map(|&j| old[j as usize]).fold(0.0, f32::max);
                much[i] = much[i].max(if step < 5 { most } else { most - 0.14 });
            }
        }
        let mut first = vec![0];
        for v in &near {
            first.push(first[first.len() - 1] + v.len() as u32);
        }
        let mut new = Self { next: near.concat(), first, faces, much, own: Vec::new() };
        new.own = new.smooth(&rest).iter().zip(&rest).map(|((at, by), r)| [by.transpose() * (r.0 - at), by.transpose() * r.1, r.2]).collect();
        new
    }

    /// The smoothed shape: where each corner is, and how it is turned.
    fn smooth(&self, s: &Skin) -> Vec<(Vec3, Mat3)> {
        let n = s.len();
        let next = |i: usize| self.next[self.first[i] as usize..self.first[i + 1] as usize].iter().map(|&j| j as usize);
        let mut at: Vec<Vec3> = s.iter().map(|v| v.0).collect();
        let busy: Vec<usize> = (0..n).filter(|&i| self.first[i] < self.first[i + 1] && (self.much[i] > 0.0 || next(i).any(|j| self.much[j] > 0.0))).collect();
        for _ in 0..40 {
            let new: Vec<Vec3> = busy.iter().map(|&i| next(i).map(|j| at[j]).sum::<Vec3>() / next(i).count() as f32).collect();
            busy.iter().zip(new).for_each(|(&i, p)| at[i] = at[i].lerp(p, 0.7));
        }
        let mut up = vec![Vec3::ZERO; n];
        for t in &self.faces {
            let [a, b, c] = t.map(|i| at[i as usize]);
            let f = (b - a).cross(c - a);
            t.iter().for_each(|&i| up[i as usize] += f);
        }
        (0..n)
            .map(|i| {
                let way = next(i).next().map_or(Vec3::X, |j| at[j] - at[i]);
                frame((at[i], up[i], way))
            })
            .collect()
    }

    fn lay(&self, s: &mut Skin) {
        if self.much.iter().all(|&m| m == 0.0) {
            return;
        }
        let soft = self.smooth(s);
        for (i, v) in s.iter_mut().enumerate().filter(|v| self.much[v.0] > 0.0) {
            let ((at, by), much) = (soft[i], self.much[i]);
            v.0 = v.0.lerp(at + by * self.own[i][0], much);
            v.1 = v.1.lerp(by * self.own[i][1], much).normalize_or(v.1);
        }
    }
}

/// An animal with its coat, which moves with its bones.
pub struct Worn {
    pub body: Body,
    /// How it stood when it got its coat.
    pub stood: Pose,
    folds: Folds,
    pub tris: Vec<Tri>,
    /// The corner of the skin each triangle goes with; none goes with the head.
    on: Vec<u32>,
    was: Vec<(Vec3, Mat3)>,
    head: (Quat, Vec3),
    /// How bloody each corner gets when it eats.
    wet: Vec<[f32; 3]>,
}

impl Worn {
    pub fn new(plan: &Plan, poses: &[&Pose], hairs: usize, rng: &mut Rng) -> Self {
        Self::grown(plan, poses, hairs, 0.005, rng)
    }

    /// With a skin of faces of this size, metres.
    pub fn grown(plan: &Plan, poses: &[&Pose], hairs: usize, cell: f32, rng: &mut Rng) -> Self {
        let body = plan.grow_traced(cell);
        let folds = Folds::new(&body, &poses.iter().map(|p| body.posed(p)).collect::<Vec<_>>());
        // It stands with open jaws: no two places of its skin touch.
        let mut a = Walker::new(plan, Vec3::ZERO, 0.0);
        for _ in 0..200 {
            a.opens(0.5);
            a.step(0.005, &Intent::STAND, beast::ground);
        }
        let pose = a.pose();
        let mut tris = Beast::coated(plan, &body, &pose, hairs, rng).0;
        let wet = scene::soaked(&tris, &a);
        let posed = body.posed(&pose);
        const CELL: f32 = 0.02;
        let at = |p: Vec3| (p / CELL).floor().as_ivec3();
        let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (i, v) in posed.iter().enumerate() {
            cells.entry(at(v.0)).or_default().push(i as u32);
        }
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let on = std::thread::scope(|s| {
            let (cells, posed) = (&cells, &posed);
            let hands: Vec<_> = tris
                .chunks(tris.len().div_ceil(threads))
                .map(|part| {
                    s.spawn(move || {
                        let near = |t: &Tri| {
                            let p = t.c[0].p;
                            let c = at(p);
                            let all = (0..27).filter_map(|k| cells.get(&(c + IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1)))).flatten();
                            all.copied().min_by(|&a, &b| posed[a as usize].0.distance_squared(p).total_cmp(&posed[b as usize].0.distance_squared(p)))
                        };
                        part.iter().map(|t| if t.kind == crate::eye::SIGHT { u32::MAX } else { near(t).unwrap_or(u32::MAX) }).collect::<Vec<_>>()
                    })
                })
                .collect();
            hands.into_iter().flat_map(|h| h.join().expect("a thread stopped")).collect()
        });
        Self { body, folds, tris, on, was: posed.into_iter().map(frame).collect(), head: pose.joints[bone::HEAD], wet, stood: pose }
    }

    /// Where its skin is in this pose, and which way out.
    pub fn skin(&self, pose: &Pose) -> Vec<(Vec3, Vec3)> {
        self.laid(pose).into_iter().map(|v| (v.0, v.1)).collect()
    }

    /// Where the skin itself is, with its folds laid.
    fn laid(&self, pose: &Pose) -> Skin {
        let mut posed = self.body.posed(pose);
        self.folds.lay(&mut posed);
        posed
    }

    /// In this pose, after so much of its meal, 0 to 1.
    pub fn at(&self, pose: &Pose, meal: f32) -> Vec<Tri> {
        let posed = self.laid(pose);
        let now: Vec<(Vec3, Mat3)> = posed.iter().copied().map(frame).collect();
        let head = pose.joints[bone::HEAD];
        let turn = head.0 * self.head.0.inverse();
        let skin = self.body.indices.len() / 3;
        let one = |k: usize| {
            let mut t = self.tris[k];
            for (c, wet) in t.c.iter_mut().zip(self.wet[k]) {
                if wet > 0.0 {
                    c.colour = scene::stained(c.colour, smooth(1.0 - meal, 1.45 - meal, wet) * wet.min(0.95));
                }
            }
            if k < skin && t.c[0].p != t.c[1].p {
                for (c, &i) in t.c.iter_mut().zip(&self.body.indices[3 * k..]) {
                    (c.p, c.n) = (posed[i as usize].0, posed[i as usize].1);
                }
                return t;
            }
            for c in &mut t.c {
                if self.on[k] == u32::MAX {
                    (c.p, c.n) = (head.1 + turn * (c.p - self.head.1), turn * c.n);
                } else {
                    let i = self.on[k] as usize;
                    let by = now[i].1 * self.was[i].1.transpose();
                    (c.p, c.n) = (now[i].0 + by * (c.p - self.was[i].0), by * c.n);
                }
            }
            t
        };
        let threads = std::thread::available_parallelism().map_or(4, usize::from);
        let part = self.tris.len().div_ceil(threads);
        std::thread::scope(|s| {
            let one = &one;
            let hands: Vec<_> = (0..threads).map(|h| s.spawn(move || (h * part..((h + 1) * part).min(self.tris.len())).map(one).collect::<Vec<_>>())).collect();
            hands.into_iter().flat_map(|h| h.join().expect("a thread stopped")).collect()
        })
    }
}

/// One picture: how both stand, how far the skin is pulled, and where the mouth
/// of the first is.
struct Shot {
    poses: [Pose; 2],
    pull: Vec3,
    mouth: Vec3,
    jaw: (Quat, Vec3),
}

pub struct Film {
    cats: [Worn; 2],
    shots: Vec<Shot>,
    flap: Vec<Tri>,
    piece: Vec<Tri>,
    held: Vec3,
}

/// How far from the teeth the skin comes along.
const REACH: f32 = 0.52;

/// What a pull at `held` makes of a corner.
fn pulled(c: &mut Corner, held: Vec3, pull: Vec3) {
    let v = c.p - held;
    let far = v.length().max(1e-6);
    let t = (1.0 - far / REACH).clamp(0.0, 1.0);
    let slope = v / far * (-2.0 * t / REACH);
    // Tight skin rises to a peak, like a tent.
    c.p += pull * t * t;
    c.n = (c.n - slope * pull.dot(c.n) / (1.0 + pull.dot(slope)).max(0.15)).normalize_or(c.n);
}

/// Marks where these and their shadows are in a picture.
pub fn touched(moved: &mut [bool], tris: &[Tri], lens: &Lens, (w, h): (usize, usize), sun: Vec3) {
    let (ahead, right, up) = lens.axes();
    for t in tris.iter().filter(|t| t.kind != crate::eye::SIGHT).step_by(7) {
        let p = t.c[0].p;
        // Itself, and where its shadow falls.
        for (q, wide) in [(p, 5), (p - sun * (p.y / sun.y), 9)] {
            let v = q - lens.eye;
            let deep = v.dot(ahead).max(0.01) * lens.view;
            let x = (v.dot(right) / deep * h as f32 + 0.5 * w as f32) as isize;
            let y = (0.5 * h as f32 - v.dot(up) / deep * h as f32) as isize;
            for y in (y - wide).max(0)..(y + wide).min(h as isize) {
                for x in (x - wide).max(0)..(x + wide).min(w as isize) {
                    moved[y as usize * w + x as usize] = true;
                }
            }
        }
    }
}

impl Film {
    /// Takes what will move out of `all`.
    pub fn new(all: &mut Vec<Tri>, Rip { held, back }: Rip, (other, from): (Vec3, Vec3), hairs: usize, rng: &mut Rng) -> Self {
        let plans = [Plan::lioness(7).with_jaws(), Plan::lioness(8).with_jaws()];
        let stand = |plan: &Plan, at: Vec3, out: Vec3| {
            let out = out.with_y(0.0).normalize();
            Walker::new(plan, (at + out * 0.78 * (plan.hip / 0.61)).with_y(0.0), (-out.x).atan2(-out.z))
        };
        let mut a = stand(&plans[0], held, back);
        let mut b = stand(&plans[1], other, from);
        let dt = 1.0 / STEPS as f32;
        for _ in 0..(1.9 * STEPS as f32) as usize {
            a.feeds(held);
            a.step(dt, &Intent::STAND, beast::ground);
        }
        for _ in 0..(2.6 * STEPS as f32) as usize {
            b.feeds(other);
            b.step(dt, &Intent::STAND, beast::ground);
        }
        let mut shots = Vec::new();
        let (mut pull, mut speed) = (Vec3::ZERO, Vec3::ZERO);
        let every = STEPS / FPS;
        for step in 0..(LONG * STEPS as f32) as usize {
            let time = step as f32 * dt;
            a.tears(held, back * 0.75 + Vec3::Y);
            if time >= GIVES && time < GIVES + dt {
                a.gives();
            }
            a.step(dt, &Intent::STAND, beast::ground);
            b.feeds(other);
            b.step(dt, &Intent::STAND, beast::ground);
            if time < GIVES {
                // Its teeth do not slip.
                let to = (a.bite_at() - held) * smooth(0.0, 0.35, time);
                speed = (to - pull) / dt;
                pull = to;
            } else {
                // The skin falls back, heavy and wet.
                speed += (pull * -(19.0f32 * 19.0) - speed * 2.0 * 0.42 * 19.0) * dt;
                pull += speed.clamp_length_max(4.0) * dt;
            }
            if step % every == 0 {
                let pose = a.pose();
                let jaw = pose.joints[bone::HEAD];
                shots.push(Shot { poses: [pose, b.pose()], pull, mouth: a.bite_at(), jaw });
            }
        }
        println!("frame, mouth, pull, paws");
        for (i, s) in shots.iter().enumerate() {
            let paw = |k: usize| plans[k].legs.iter().map(|l| s.poses[k].joints[l.foot].1).fold(Vec3::ZERO, |a, b| a + b);
            println!("SHOT {i} {} {} {} {}", s.mouth, s.pull, paw(0), s.poses[1].joints[bone::HEAD].1 + paw(1));
        }
        let near = |t: &mut Tri| t.kind != beast::EARTH && t.kind != beast::GRASS && scene::tears(t.kind) && t.c[0].p.distance(held) < REACH + 0.02;
        let mut flap: Vec<Tri> = all.extract_if(.., near).collect();
        let piece = flap
            .extract_if(.., |t| {
                let p = t.c[0].p;
                let ragged = 0.022 * noise(vec2(p.x * 31.0 + p.y * 17.0, p.z * 31.0)) + 0.010 * noise(vec2(p.x * 90.0, p.z * 90.0 + p.y * 60.0));
                p.distance(held) + ragged < 0.075
            })
            .collect();
        let cats = [0, 1].map(|k| Worn::new(&plans[k], &shots.iter().step_by(4).map(|s| &s.poses[k]).collect::<Vec<_>>(), hairs, rng));
        Self { cats, shots, flap, piece, held }
    }

    /// All that moves, in this picture.
    fn parts(&self, i: usize) -> Parts {
        let s = &self.shots[i];
        let time = i as f32 / FPS as f32;
        let mut flap = self.flap.clone();
        flap.iter_mut().flat_map(|t| &mut t.c).for_each(|c| pulled(c, self.held, s.pull));
        let mut piece = self.piece.clone();
        let off = self.shots.iter().enumerate().take_while(|s| (s.0 as f32 / FPS as f32) < GIVES).last().map_or(0, |s| s.0);
        if i <= off {
            piece.iter_mut().flat_map(|t| &mut t.c).for_each(|c| pulled(c, self.held, s.pull));
        } else {
            // It hangs from the mouth and goes in, bite by bite.
            let last = &self.shots[off];
            let turn = s.jaw.0 * last.jaw.0.inverse();
            let eaten = smooth(0.35, 2.0, time - GIVES);
            let inward = (s.jaw.1 - s.mouth).normalize() * 0.022 * smooth(0.0, 0.4, time - GIVES);
            for c in piece.iter_mut().flat_map(|t| &mut t.c) {
                pulled(c, self.held, last.pull);
                let v = turn * (c.p - last.mouth) * (1.0 - 0.80 * eaten);
                (c.p, c.n) = (s.mouth + inward + v, turn * c.n);
            }
        }
        flap.extend(piece);
        let [a, b] = [0, 1].map(|k| self.cats[k].at(&s.poses[k], 1.0));
        // Halves, so that every hand has one to sort.
        let cut = |mut v: Vec<Tri>| {
            let hind = v.split_off(v.len() / 2);
            [v, hind]
        };
        let mut all: Parts = cut(a).into_iter().chain(cut(b)).collect();
        all.push(flap);
        all
    }

    /// Draws the pictures `SHOTS=from,to,step` into the folder `out`, those
    /// that are not there yet.
    pub fn shoot(&self, mut scene: Scene, (lens, size, rays): (&Lens, (usize, usize), usize), light: f32, out: &str) {
        std::fs::create_dir_all(out).expect("a folder");
        let asked: Vec<usize> = std::env::var("SHOTS").ok().map(|s| s.split(',').map(|v| v.parse().expect("a number")).collect()).unwrap_or(vec![0, self.shots.len(), 1]);
        // Where nothing moves in the whole film, all pictures share one, drawn
        // with more light.
        let (w, h) = size;
        let mut moved = vec![false; w * h];
        for i in (0..self.shots.len()).step_by(3) {
            self.parts(i).iter().for_each(|p| touched(&mut moved, p, lens, size, scene.sun));
        }
        println!("{:.0} % of the picture moves", 100.0 * moved.iter().filter(|m| **m).count() as f32 / moved.len() as f32);
        if asked[1] - asked[0] > 1 {
            scene.change(self.parts(asked[0]));
            let still = moved.iter().map(|m| !m).collect();
            scene.only = Some((still, vec![Vec3::ZERO; w * h]));
            let once = scene.picture(lens, size, 3 * rays);
            scene.only = Some((moved, once));
        }
        for i in (asked[0]..asked[1].min(self.shots.len())).step_by(asked.get(2).copied().unwrap_or(1)) {
            let name = format!("{out}/{i:04}.png");
            if std::path::Path::new(&name).exists() {
                continue;
            }
            let t0 = std::time::Instant::now();
            scene.change(self.parts(i));
            let sorted = t0.elapsed().as_secs_f32();
            save(&name, &scene.picture(lens, size, rays), size.0, light);
            println!("{name}: sorted {sorted:.1} s, drawn {:.1} s", t0.elapsed().as_secs_f32());
        }
    }
}
