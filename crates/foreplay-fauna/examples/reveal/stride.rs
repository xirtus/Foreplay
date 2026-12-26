//! An ostrich that runs, with its plumes, its bare skin, its muscles, or its bones.
//!
//! What `portrait/ostrich_inside.rs` builds for a bird that stands is hung on the bones of the
//! `Strider`: bones stiff, a muscle ring by ring from where it starts to where it ends. As it
//! grows shorter it swells, so that it keeps its volume, and more so while its foot pushes.

use crate::layers;
use crate::slide::number;
use crate::trace::{Corner, Gone, Lens, Peel, Rng, Scene, Tri};
use crate::{GRIDS, Grid, beast, corner, eye, hummingbird_inside as inside, ostrich as bird, save, scene, sheet, slide, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::Pose;
use foreplay_fauna::ostrich::{self as plan, BALL, BROW, EYE_AT, LEG, Part, WING};
use foreplay_fauna::shape::{luck, nets};
use foreplay_fauna::wing::Held;
use matsynth::tissue::Tissue;
use std::f32::consts::{PI, TAU};

const MM: f32 = 1000.0;
/// Kinds of the ostrich's own portrait start here.
const OWN: u16 = 200;
/// Its joints, as `foreplay_fauna::ostrich` counts them.
const LEGS: [usize; 2] = [8, 13];
const WINGS: usize = 18;

/// Triangles at rest in millimetres, and what each corner hangs on.
#[derive(Default)]
struct Coat {
    tris: Vec<Tri>,
    on: Vec<[u32; 3]>,
    held: Vec<Held>,
}

impl Coat {
    fn hang(&mut self, held: Held) -> u32 {
        self.held.push(held);
        self.held.len() as u32 - 1
    }
    fn fill(&mut self, held: Held) {
        let h = self.hang(held);
        self.on.resize(self.tris.len(), [h; 3]);
    }
    /// All of it in this pose, in metres.
    fn posed(&self, pose: &Pose, rest: &[Vec3]) -> Vec<Tri> {
        let mut out = self.tris.clone();
        let hands = std::thread::available_parallelism().map_or(1, usize::from);
        let some = out.len().div_ceil(hands).max(1);
        std::thread::scope(|s| {
            for (tris, on) in out.chunks_mut(some).zip(self.on.chunks(some)) {
                s.spawn(move || {
                    for (t, on) in tris.iter_mut().zip(on) {
                        for (c, h) in t.c.iter_mut().zip(on) {
                            (c.p, c.n) = go(pose, rest, &self.held[*h as usize], c.p, c.n);
                        }
                    }
                });
            }
        });
        out
    }
    fn still(&self) -> Vec<Tri> {
        self.tris.iter().map(small).collect()
    }
}

fn small(t: &Tri) -> Tri {
    let mut t = *t;
    t.c.iter_mut().for_each(|c| c.p /= MM);
    t
}

fn go(pose: &Pose, rest: &[Vec3], held: &Held, p: Vec3, n: Vec3) -> (Vec3, Vec3) {
    let (mut q, mut m) = (Vec3::ZERO, Vec3::ZERO);
    for (&k, &w) in held.0.iter().zip(&held.1) {
        let (turn, at) = pose.joints[k as usize];
        q += w * (at + turn * (p - rest[k as usize]) / MM);
        m += w * (turn * n);
    }
    (q, m.normalize_or(n))
}

/// A sheet of its inside with what every ring hangs on.
struct Rope {
    first: usize,
    faces: usize,
    nu: usize,
    mids: Vec<Vec3>,
    held: Vec<Held>,
    /// A muscle, and which leg pushes with it.
    meat: Option<Option<usize>>,
    /// It spans free from the trunk to its leg.
    free: bool,
}

#[derive(Default)]
struct Inside {
    /// At rest, in metres.
    tris: Vec<Tri>,
    ropes: Vec<Rope>,
}

fn four(shares: &[(usize, f32)]) -> Held {
    let mut all = shares.to_vec();
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    all.truncate(4);
    let sum: f32 = all.iter().map(|s| s.1).sum();
    let mut held: Held = ([0; 4], [0.0; 4]);
    for (k, (b, w)) in all.into_iter().enumerate() {
        held.0[k] = b as u8;
        held.1[k] = w / sum;
    }
    held
}

/// How far along its leg a place lies: the shares of thigh, shank, foot, and both toes.
fn along(p: Vec3) -> [f32; 5] {
    let p = p.with_x(p.x.abs());
    let past = |k: usize, soft: f32| {
        let way = (LEG[k] - LEG[k - 1]).normalize() + (LEG[k + 1] - LEG[k]).normalize();
        smooth(-soft, soft, (p - LEG[k]).dot(way.normalize()))
    };
    let (knee, hock, ankle) = (past(1, 45.0), past(2, 34.0), past(3, 22.0));
    let ahead = (p - LEG[3].with_y(0.0)).dot((LEG[4] - LEG[3]).with_y(0.0).normalize());
    let toes = smooth(64.0, 112.0, ahead) * ankle;
    [1.0 - knee, knee * (1.0 - hock), knee * hock * (1.0 - ankle), knee * hock * ankle * (1.0 - toes), knee * hock * toes]
}

/// How far a place is from its leg's bones.
fn off_leg(p: Vec3) -> f32 {
    let p = p.with_x(p.x.abs());
    LEG.windows(2)
        .map(|w| {
            let t = ((p - w[0]).dot(w[1] - w[0]) / w[0].distance_squared(w[1])).clamp(0.0, 1.0);
            p.distance(w[0].lerp(w[1], t))
        })
        .fold(f32::MAX, f32::min)
}

fn off_wing(p: Vec3) -> f32 {
    let p = p.with_x(p.x.abs());
    WING.windows(2)
        .map(|w| {
            let t = ((p - w[0]).dot(w[1] - w[0]) / w[0].distance_squared(w[1])).clamp(0.0, 1.0);
            p.distance(w[0].lerp(w[1], t))
        })
        .fold(f32::MAX, f32::min)
}

fn body(p: Vec3) -> Vec<(usize, f32)> {
    let (away, _) = plan::gullet(p);
    let part = if p.distance(BROW) < 190.0 && p.y > BROW.y - 110.0 { Part::Head } else if away < 90.0 && p.z > 300.0 { Part::Neck } else { Part::Trunk };
    let h = plan::held(part, p);
    (0..4).map(|k| (h.0[k] as usize, h.1[k])).filter(|s| s.1 > 0.0).collect()
}

impl Inside {
    fn of(open: crate::ostrich_inside::Open) -> [Self; 3] {
        GRIDS.with_borrow_mut(Vec::clear);
        let mut tris = Vec::new();
        crate::ostrich_inside::build(&mut tris, open);
        let grids: Vec<Grid> = GRIDS.with_borrow_mut(std::mem::take);
        let mut all: [Self; 3] = Default::default();
        let mut fan = usize::MAX;
        for (number, g) in grids.iter().enumerate() {
            let faces = 2 * g.nu * g.nv;
            let of = &tris[g.first..g.first + faces];
            // The middle of every ring.
            let row = |j: usize| {
                let (from, late) = if j < g.nv { (j, 0) } else { (g.nv - 1, 2) };
                (0..g.nu).map(|i| of[2 * (from * g.nu + i)].c[late].p).collect::<Vec<_>>()
            };
            let rows: Vec<Vec<Vec3>> = (0..=g.nv).map(row).collect();
            let mids: Vec<Vec3> = rows.iter().map(|r| r.iter().sum::<Vec3>() / r.len() as f32).collect();
            let mid = mids.iter().sum::<Vec3>() / mids.len() as f32;
            let kind = of[0].kind;
            let side = usize::from(mid.x < 0.0);
            let leg = LEGS[side];
            let far: Vec<f32> = mids.iter().map(|p| off_leg(*p)).collect();
            let most = far.iter().copied().fold(0.0, f32::max);
            let dye = of[of.len() / 2].c[0].colour;
            let string = kind == inside::BONE && dye.distance(vec3(0.70, 0.67, 0.60)) < 0.12;
            let stiff = kind == inside::BONE && !string;
            let on_leg = |p: Vec3| {
                let a = along(p);
                (0..5).map(|k| (leg + k, a[k])).collect::<Vec<_>>()
            };
            let low = mid.y < LEG[1].y - 90.0 && mid.x.abs() > 70.0;
            let held: Vec<Held> = if off_wing(mid) < 46.0 && mids.iter().all(|p| off_wing(*p) < 60.0) {
                vec![four(&[(WINGS + side, 1.0)]); mids.len()]
            } else if stiff {
                let leg = low || (most < 52.0 && mid.x.abs() > 60.0);
                vec![four(&if leg { on_leg(mid) } else { body(mid) }); mids.len()]
            } else {
                // The first fifteen of the flank pull at the thigh and the shin, from the hip shield; all
                // others there stay on the trunk, however near the knee comes to them.
                if g.nu == 36 && mids[0].distance(vec3(mids[0].x.signum() * 38.0, 1300.0, 80.0)) < 4.0 {
                    fan = number;
                }
                let thigh = (fan..fan.saturating_add(15)).contains(&number);
                let n = mids.len() - 1;
                let (a, b) = if thigh { (1.0, 0.0) } else if low { (0.0, 0.0) } else { (1.0, 1.0) };
                mids.iter()
                    .enumerate()
                    .map(|(j, p)| {
                        let share = a + (b - a) * smooth(0.10, 0.92, j as f32 / n as f32);
                        let mut all: Vec<(usize, f32)> = body(*p).into_iter().map(|(k, w)| (k, w * share)).collect();
                        all.extend(on_leg(*p).into_iter().map(|(k, w)| (k, w * (1.0 - share))));
                        four(&all)
                    })
                    .collect()
            };
            let meat = (kind == inside::MEAT).then_some((low || (fan..fan.saturating_add(15)).contains(&number)).then_some(side));
            // What it is made of.
            let near = |c: Vec3| dye.distance(c) < 0.06;
            use crate::flamingo_inside::{ARTERY, NERVE, RING, VEIN};
            let what = match kind {
                inside::BONE if string => Tissue::Sinew,
                inside::BONE => Tissue::Bone,
                inside::MEAT => Tissue::Muscle,
                _ if near(ARTERY) => Tissue::Artery,
                _ if near(VEIN) => Tissue::Vein,
                _ if near(NERVE) => Tissue::Nerve,
                _ if near(RING) => Tissue::Gristle,
                _ if near(vec3(0.62, 0.235, 0.20)) => Tissue::Lung,
                _ if near(vec3(0.150, 0.026, 0.017)) => Tissue::Liver,
                _ if near(vec3(0.54, 0.27, 0.205)) => Tissue::Gut,
                _ if near(vec3(0.36, 0.215, 0.135)) => Tissue::Colon,
                _ if dye.x > 0.42 && dye.y > 0.34 => Tissue::Sinew,
                _ if dye.x < 0.32 => Tissue::Heart,
                _ => Tissue::Stomach,
            };
            let mut run = vec![0.0f32];
            for w in mids.windows(2) {
                run.push(run[run.len() - 1] + w[0].distance(w[1]));
            }
            let long = run[g.nv].max(1.0);
            let round = rows.iter().map(|r| (0..r.len()).map(|i| r[i].distance(r[(i + 1) % r.len()])).sum::<f32>()).fold(0.0, f32::max);
            let me = &mut all[match what {
                Tissue::Bone => 0,
                Tissue::Muscle | Tissue::Sinew => 1,
                _ => 2,
            }];
            let first = me.tris.len();
            for (f, t) in of.iter().enumerate() {
                let (j, i) = (f / 2 / g.nu, f / 2 % g.nu);
                let places = if f % 2 == 0 { [(j, i), (j, i + 1), (j + 1, i)] } else { [(j, i + 1), (j + 1, i + 1), (j + 1, i)] };
                let mut t = small(t);
                t.kind = layers::kind(what);
                for (c, (j, i)) in t.c.iter_mut().zip(places) {
                    let s = run[j] / long;
                    let way = (mids[(j + 1).min(g.nv)] - mids[j.saturating_sub(1)]).normalize_or(Vec3::Y);
                    c.uv = vec2(i as f32 / g.nu as f32 * round, run[j]) / MM;
                    c.colour = match what {
                        Tissue::Muscle => vec3(smooth(0.0, 0.16, s) * smooth(1.0, 0.80, s), 0.0, luck(number as f32, 5.0)),
                        Tissue::Sinew => vec3(0.0, 0.0, luck(number as f32, 5.0)),
                        _ => way,
                    };
                }
                me.tris.push(t);
            }
            me.ropes.push(Rope { first, faces, nu: g.nu, mids, held, meat, free: (fan..fan.saturating_add(15)).contains(&number) });
        }
        all
    }

    /// In this pose, with how hard each leg pushes.
    fn posed(&self, pose: &Pose, rest: &[Vec3], push: [f32; 2]) -> Vec<Tri> {
        let mut out = self.tris.clone();
        for r in &self.ropes {
            let mut at: Vec<(Vec3, Quat)> = r
                .mids
                .iter()
                .zip(&r.held)
                .map(|(p, h)| {
                    let first = pose.joints[h.0[0] as usize].0;
                    let turn = h.0.iter().zip(h.1).fold(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0), |q, (&k, w)| {
                        let t = pose.joints[k as usize].0;
                        q + t * if t.dot(first) < 0.0 { -w } else { w }
                    });
                    (go(pose, rest, h, *p, Vec3::Y).0, turn.normalize())
                })
                .collect();
            if r.free {
                // It keeps the bow it had at rest, on the straight line between its new ends.
                let n = r.mids.len() - 1;
                let trunk = pose.joints[0].0;
                let (a, b) = (r.mids[0] / MM, r.mids[n] / MM);
                let (now_a, now_b) = (at[0].0, at[n].0);
                let turn = Quat::from_rotation_arc((trunk * (b - a)).normalize(), (now_b - now_a).normalize()) * trunk;
                for (j, (p, q)) in at.iter_mut().enumerate() {
                    let s = (r.mids[j] / MM - a).dot(b - a) / a.distance_squared(b);
                    *p = now_a.lerp(now_b, s) + turn * (r.mids[j] / MM - a.lerp(b, s));
                    *q = turn;
                }
            }
            let long = |p: &mut dyn Iterator<Item = Vec3>| {
                let all: Vec<Vec3> = p.collect();
                all.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>()
            };
            let (now, was) = (long(&mut at.iter().map(|a| a.0)), long(&mut r.mids.iter().map(|p| *p / MM)));
            let n = r.mids.len() - 1;
            let full = |j: usize| match r.meat {
                Some(leg) => {
                    let belly = (PI * j as f32 / n as f32).sin();
                    let thick = (was / now.max(0.3 * was)).clamp(0.6, 1.8).sqrt();
                    1.0 + ((thick - 1.0) * 1.15 + 0.10 * leg.map_or(0.0, |l| push[l])) * belly
                }
                None => 1.0,
            };
            for (f, t) in out[r.first..r.first + r.faces].iter_mut().enumerate() {
                let j = f / 2 / r.nu;
                for (c, j) in t.c.iter_mut().zip(if f % 2 == 0 { [j, j, j + 1] } else { [j, j + 1, j + 1] }) {
                    let (mid, turn) = at[j];
                    c.p = mid + turn * (c.p - r.mids[j] / MM) * full(j);
                    c.n = turn * c.n;
                }
            }
        }
        out
    }
}

/// The game's bird lets its knee slip out of joint at the end of a long step, under its plumes. Here
/// the thigh goes further back and the heel comes up until the shank reaches.
fn mend(pose: &mut Pose, rest: &[Vec3]) {
    for k in LEGS {
        let (thigh, hip) = pose.joints[k];
        let (sole, ankle) = pose.joints[k + 3];
        let ball = pose.joints[k + 4].1;
        let (long, short) = (rest[k + 1].distance(rest[k + 2]) / MM, rest[k + 2].distance(rest[k + 3]) / MM);
        let whole = 0.992 * (long + short);
        let round = pose.joints[0].0;
        let side = (round * Vec3::X).normalize();
        let at = |s: f32| {
            let thigh = Quat::from_axis_angle(side, 0.75 * s) * thigh;
            let roll = Quat::from_axis_angle(side, 0.55 * s);
            (thigh, hip + thigh * (rest[k + 1] - rest[k]) / MM, roll * sole, ball + roll * (ankle - ball))
        };
        let slack = |s: f32| {
            let (_, knee, _, ankle) = at(s);
            whole - knee.distance(ankle)
        };
        let (mut low, mut high) = (0.0f32, 1.0f32);
        if slack(0.0) < 0.0 {
            for _ in 0..20 {
                let mid = 0.5 * (low + high);
                if slack(mid) < 0.0 { low = mid } else { high = mid }
            }
        } else {
            high = 0.0;
        }
        let (thigh, knee, sole, ankle) = at(high);
        // Still too far: the foot comes to the leg, never the leg off the foot.
        let short_by = (ankle - knee).normalize() * (ankle.distance(knee) - whole).max(0.0);
        let ankle = ankle - short_by;
        pose.joints[k + 4].1 -= short_by;
        // The hock bends back.
        let d = (ankle - knee).length().min(whole);
        let way = (ankle - knee).normalize();
        let x = (d * d + long * long - short * short) / (2.0 * d);
        let back = side.cross(way);
        let back = if back.dot(round * Vec3::Z) > 0.0 { -back } else { back };
        let hock = knee + way * x + back * (long * long - x * x).max(0.0).sqrt();
        let turn = |was: Vec3, now: Vec3| {
            let frame = |d: Vec3, x: Vec3| {
                let d = d.normalize();
                let x = (x - d * x.dot(d)).normalize();
                bevy_math::Mat3::from_cols(x, d, x.cross(d))
            };
            Quat::from_mat3(&(frame(now, side) * frame(was, Vec3::X).transpose()))
        };
        pose.joints[k] = (thigh, hip);
        pose.joints[k + 1] = (turn(rest[k + 2] - rest[k + 1], hock - knee), knee);
        pose.joints[k + 2] = (turn(rest[k + 3] - rest[k + 2], ankle - hock), hock);
        pose.joints[k + 3] = (sole, ankle);
    }
}

/// Its plumes and down, and the skin under them.
fn coat(rng: &mut Rng, share: f32) -> (Coat, Coat) {
    let (mut hair, mut skin) = (Coat::default(), Coat::default());
    let boxes = [
        (Part::Head, vec3(-72.0, 1870.0, 410.0), vec3(72.0, 2010.0, 668.0), 1.3),
        (Part::Neck, vec3(-120.0, 1080.0, 390.0), vec3(120.0, 1872.0, 650.0), 2.4),
        (Part::Trunk, vec3(-280.0, 860.0, -680.0), vec3(280.0, 1420.0, 560.0), 8.0),
        (Part::Leg, vec3(0.0, -6.0, -140.0), vec3(280.0, 880.0, 250.0), 2.2),
        (Part::Leg, vec3(-10.0, 872.0, -160.0), vec3(330.0, 1180.0, 280.0), 5.0),
    ];
    for (part, low, high, cell) in boxes {
        let grown = nets(low, high, cell, &|p| plan::far(part, p));
        let dye: Vec<Vec3> = grown.p.iter().map(|&p| plan::dye(part, p)).collect();
        let sides: &[f32] = if part == Part::Leg { &[1.0, -1.0] } else { &[1.0] };
        for &s in sides {
            let side = vec3(s, 1.0, 1.0);
            let on: Vec<u32> = grown.p.iter().map(|&p| skin.hang(plan::held(part, p * side))).collect();
            let kind = OWN + if part == Part::Leg { bird::LEGS } else { bird::HIDE };
            for t in &grown.tris {
                let t = if s < 0.0 { [t[0], t[2], t[1]] } else { *t };
                let c = t.map(|i| {
                    let mut c = corner(grown.p[i] * side, grown.n[i] * side, dye[i]);
                    c.uv = vec2(if part == Part::Head { plan::horn(grown.p[i] - BROW) } else { 0.0 }, 0.0);
                    c
                });
                skin.tris.push(Tri { c, kind });
                skin.on.push(t.map(|i| on[i]));
                let mid = (c[0].p + c[1].p + c[2].p) / 3.0 * side;
                let area = 0.5 * (c[1].p - c[0].p).cross(c[2].p - c[0].p).length();
                let d = plan::down(part, mid);
                if rng.next() < area * d.many * share.max(0.4) {
                    let n = (grown.n[t[0]] + grown.n[t[1]] + grown.n[t[2]]).normalize_or(Vec3::Y);
                    let own = rng.next();
                    let way = d.way + (vec3(rng.next(), rng.next(), rng.next()) - 0.5) * 0.9;
                    let way = (way - n * way.dot(n)).normalize_or(Vec3::Z);
                    let long = d.long * (0.55 + 0.75 * own);
                    let up = d.up * (0.6 + 0.8 * rng.next());
                    let b = mid + (n * up * 1.5 + way * 0.45) * long * 0.5;
                    let tip = mid + (n * up + way) * long * 0.8 + Vec3::NEG_Y * 0.10 * long;
                    let shade = 0.62 + 0.62 * rng.next();
                    let line = [mid - n * 0.3, b, tip].map(|p| p * side);
                    bird::hair(&mut hair.tris, line, d.fat * (0.7 + 0.6 * own) * 1.3, (n + way * 0.2).normalize() * side, d.colour * shade);
                    hair.fill(plan::held(part, mid * side));
                }
            }
        }
    }
    for f in plan::plumes(share) {
        bird::plume(&mut hair.tris, &f, rng);
        hair.fill(plan::held_plume(&f));
    }
    let skull = plan::held(Part::Head, BROW);
    for s in [1.0f32, -1.0] {
        for (line, fat) in plan::lashes() {
            crate::otter::bristle(&mut hair.tris, line.map(|p| BROW + p * vec3(s, 1.0, 1.0)), fat, vec3(0.018, 0.013, 0.011));
            hair.fill(skull);
        }
    }
    hair.tris.iter_mut().for_each(|t| t.kind += OWN);
    (hair, skin)
}

/// A strip of dry plain along +z, from `a` to `b`.
pub fn strip(tris: &mut Vec<Tri>, a: f32, b: f32, rng: &mut Rng) {
    let top = |p: Vec2| beast::ground(p) + 0.006 * crate::macaw::noise(p * 7.0) + 0.0022 * crate::macaw::noise(p * 41.0);
    let far = |t: f32| (2.0 * t - 1.0).signum() * (2.0 * t - 1.0).abs().powf(2.6) * 160.0;
    sheet(tris, beast::EARTH, 700, 1600, |u, v| {
        let p = vec2(far(u), a - 60.0 + (b - a + 120.0) * v);
        let e = 0.006 + 0.004 * p.x.abs();
        let lean = vec2(top(p + Vec2::X * e) - top(p - Vec2::X * e), top(p + Vec2::Y * e) - top(p - Vec2::Y * e)) / (2.0 * e);
        corner(vec3(p.x, top(p), p.y), vec3(-lean.x, 1.0, -lean.y).normalize(), Vec3::ZERO)
    });
    let many = (number("TUFTS", 700.0) * (b - a)) as usize;
    for _ in 0..many {
        let side = if rng.next() < 0.5 { 1.0 } else { -1.0 };
        let x = side * (0.2 + 60.0 * rng.next().powf(2.4));
        let p = vec2(x, a - 40.0 + (b - a + 80.0) * rng.next());
        let path = smooth(1.3, 0.4, x.abs());
        if rng.next() < 0.6 * path || crate::macaw::noise(p * 0.5) + 0.5 * crate::macaw::noise(p * 1.9) < -0.1 {
            continue;
        }
        let tall = (0.10 + 0.22 * rng.next()) * (1.0 - 0.5 * path);
        let straw = vec3(0.50, 0.37, 0.185).lerp(vec3(0.36, 0.285, 0.130), rng.next()) * (0.75 + 0.4 * rng.next());
        let wide = 0.0014 + 0.00040 * x.abs();
        for _ in 0..(7.0 + 8.0 * rng.next()) as usize {
            let (turn, lean) = (rng.next() * TAU, 0.10 + 0.55 * rng.next());
            let out = vec3(turn.cos(), 0.0, turn.sin());
            let foot = p + vec2(out.x, out.z) * rng.next() * (0.02 + 0.12 * tall);
            let root = vec3(foot.x, top(foot) - 0.004, foot.y);
            let long = tall * (0.55 + 0.6 * rng.next());
            let at = |t: f32| root + (Vec3::Y * (1.0 - 0.35 * lean * t) + out * lean * t) * long * t;
            let across = vec3(-out.z, 0.0, out.x);
            let n = (Vec3::Y * 0.7 + out * 0.4 + across * (rng.next() - 0.5)).normalize();
            let own = 0.85 + 0.3 * rng.next();
            for i in 0..2 {
                let [t, e] = [i, i + 1].map(|i| i as f32 / 2.0);
                let c = |t: f32, x: f32| Corner { p: at(t) + across * wide * (1.0 - 0.9 * t) * x, n, colour: straw * own * (0.45 + 0.65 * t), uv: Vec2::ZERO };
                tris.push(Tri { c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)], kind: beast::GRASS });
                tris.push(Tri { c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)], kind: beast::GRASS });
            }
        }
    }
}

/// `FRAMES`: a line for each picture with its file, the time, the camera and its target beside
/// the bird, the height seen, and where along it plumes, skin, muscles and organs are gone.
pub fn draw(size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let said = |s: &str| println!("{s} {:.1} s", t0.elapsed().as_secs_f32());
    let script = std::fs::read_to_string(std::env::var("FRAMES").expect("FRAMES names a file")).expect("the frames");
    let shots: Vec<(String, Vec<f32>)> = script
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut w = l.split_whitespace();
            (w.next().expect("a file").to_owned(), w.map(|v| v.parse().expect("a number")).collect())
        })
        .collect();
    let pace = number("SPEED", 12.0);
    let last = shots.iter().map(|s| s.1[0]).fold(0.0, f32::max);
    let mut rng = Rng(11);
    let mut world = Vec::new();
    strip(&mut world, 0.0, pace * last + 4.0, &mut rng);
    said("land");
    let [bones, flesh, organs] = Inside::of(if number("ORGANS", 0.0) > 0.0 { crate::ostrich_inside::Open::Inside } else { crate::ostrich_inside::Open::Muscles });
    let (hair, skin) = coat(&mut rng, number("PLUMES", 1.0));
    println!("{} faces of plumes, {} of flesh, {} of bone", hair.tris.len(), flesh.tris.len(), bones.tris.len());
    let still = [hair.still(), skin.still()];
    said("bird");
    let rest = plan::joints();
    // It has run up already when the film begins.
    let mut one = plan::Strider::new(Vec3::ZERO, 0.0, 0.4);
    one.wish = plan::Wish::Go { to: Vec3::Z * 9000.0, pace };
    let dt = 1.0 / 240.0;
    let mut clock = -8.0f32;
    // It starts where it will come by zero at time zero.
    let mut trial = one.clone();
    for _ in 0..(8.0 / dt) as usize {
        trial.step(dt, |_| 0.0);
    }
    one = plan::Strider::new(Vec3::NEG_Z * trial.at.z, 0.0, 0.4);
    one.wish = plan::Wish::Go { to: Vec3::Z * 9000.0, pace };
    let feather = bird::Ostrich { tris: Vec::new() };
    let borrowed = beast::Beast::shell(&foreplay_fauna::Plan::zebra(5));
    let m = |k: u16, c: &Corner, front: bool, fine: f32| {
        if k >= OWN {
            feather.matter(k - OWN, &Corner { p: c.p * MM, ..*c }, fine * MM)
        } else if k >= 40 {
            slide::matter(k, c, fine)
        } else {
            borrowed.matter(k, c, fine)
        }
    };
    let sun = (vec3(-0.75, 0.62, 0.55), vec3(3.6, 3.1, 2.4) * PI * 0.6, 0.02);
    // Bush and thorn trees far off; the seam of their circle lies behind the camera.
    let veld = veld(sun.0);
    let mut scene = Scene::new(world, &m, &scene::blue, &veld, sun);
    said("sorted");
    let mut push = [0.0f32; 2];
    for (i, (out, n)) in shots.iter().enumerate() {
        while clock < n[0] - dt {
            one.step(dt, |p| beast::ground(vec2(p.x, p.z)));
            clock += dt;
            for (p, on) in push.iter_mut().zip(one.stands()) {
                *p += (f32::from(on) - *p) * (1.0 - (-dt * 22.0).exp());
            }
        }
        if std::path::Path::new(out).exists() {
            continue;
        }
        // To the very moment, or slow motion would jerk.
        let mut now = one.clone();
        now.step((n[0] - clock).max(1e-5), |p| beast::ground(vec2(p.x, p.z)));
        let mut pose = now.pose();
        mend(&mut pose, &rest);
        // The camera glides beside it and does not bounce with it.
        let base = vec3(0.0, 0.0, pace * n[0]);
        let (eye, to) = (base + Vec3::from_slice(&n[1..]), base + Vec3::from_slice(&n[4..]));
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[7] / far, open: 0.0, focus: far };
        let way = Vec3::Z;
        let gone = |k: usize| Gone::Slab { way, from: base.z + n[8 + 2 * k], to: base.z + n[9 + 2 * k] };
        let peel = |now: Vec<Tri>, was: Vec<Tri>, cut: Option<Tissue>, gone: Gone| {
            let mut p = Peel::new(now, was, cut.map(layers::kind));
            p.gone = gone;
            p
        };
        let Gone::Slab { from, to: end, .. } = gone(1) else { unreachable!() };
        // Flesh only where the skin is off, or a sinew could stand out of it.
        let [skin_a, skin_b, meat_a, meat_b] = [n[10], n[11], n[12], n[13]].map(|z| base.z + z);
        let bare = if meat_b - meat_a < 1e-3 || meat_a > skin_b {
            Gone::Beyond { way, from: skin_a - 0.02, to: skin_b + 0.02 }
        } else if meat_b >= skin_b {
            Gone::Beyond { way, from: skin_a - 0.02, to: meat_a }
        } else {
            gone(2)
        };
        scene.peels = vec![
            peel(hair.posed(&pose, &rest), still[0].clone(), None, gone(0)),
            peel(skin.posed(&pose, &rest), still[1].clone(), None, gone(1)),
            peel(bones.posed(&pose, &rest, push), bones.tris.clone(), Some(Tissue::SawnBone), Gone::Beyond { way, from, to: end }),
            peel(flesh.posed(&pose, &rest, push), flesh.tris.clone(), Some(Tissue::CutMuscle), bare),
            peel(organs.posed(&pose, &rest, push), organs.tris.clone(), Some(Tissue::CutMuscle), if meat_b - meat_a < 1e-3 { bare } else { gone(3) }),
        ];
        let skull = plan::held(Part::Head, BROW);
        let mut eyes = Vec::new();
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(&mut eyes, eye::AnimalEye::Ostrich, EYE_AT * side, [plan::look() * side, Vec3::Z], [BALL, 0.76 * BALL], |p| go(&pose, &rest, &skull, BROW + p, Vec3::Y).0);
        }
        // Something small must go along with the eyes.
        let far_off = corner(Vec3::Y * -50.0, Vec3::Y, Vec3::ZERO);
        scene.change(vec![eyes, vec![Tri { c: [far_off; 3], kind: beast::EARTH }]]);
        scene.blind = n[14] > n[15] - 1e-3 && n[12] > 8.0;
        let glow = vec3(1.0, 0.93, 0.80) * number("LINE", 0.9);
        scene.lines = n[8..16].iter().map(|z| (base.z + *z, glow)).collect();
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 0.50));
        said(out);
    }
}

/// The same land, worked out once for every small step of the way one looks:
/// from picture to picture it stays as it is.
pub fn veld(sun: Vec3) -> impl Fn(Vec3) -> Vec3 + Sync {
    kept(move |d| savanna(d, sun))
}

/// What lies far off in every direction, remembered.
pub fn kept(land: impl Fn(Vec3) -> Vec3 + Sync) -> impl Fn(Vec3) -> Vec3 + Sync {
    const STEP: f32 = 2.4e-4;
    const SIDE: usize = 64;
    const LOW: f32 = -0.8;
    let wide = (TAU / STEP) as usize / SIDE + 2;
    let high = (2.4 / STEP) as usize / SIDE + 2;
    let tiles: Vec<std::sync::OnceLock<Vec<Vec3>>> = (0..wide * high).map(|_| std::sync::OnceLock::new()).collect();
    move |d: Vec3| {
        let level = d.x.hypot(d.z);
        let (a, b) = ((d.x.atan2(d.z) + PI) / STEP, (d.y.atan2(level) - LOW) / STEP);
        if b < 0.0 {
            return land(d);
        }
        let (i, j) = (a as usize / SIDE, b as usize / SIDE);
        // Each has a row and a column more than it covers, to go smoothly to the next.
        let tile = tiles[j * wide + i].get_or_init(|| {
            (0..(SIDE + 1) * (SIDE + 1))
                .map(|k| {
                    let (x, y) = (k % (SIDE + 1), k / (SIDE + 1));
                    let (a, b) = ((i * SIDE + x) as f32 * STEP - PI, (j * SIDE + y) as f32 * STEP + LOW);
                    land(vec3(a.sin() * b.cos(), b.sin(), a.cos() * b.cos()))
                })
                .collect()
        });
        let (x, y) = (a - (i * SIDE) as f32, b - (j * SIDE) as f32);
        let (u, v) = ((x as usize).min(SIDE - 1), (y as usize).min(SIDE - 1));
        let at = |u: usize, v: usize| tile[v * (SIDE + 1) + u];
        at(u, v).lerp(at(u + 1, v), x - u as f32).lerp(at(u, v + 1).lerp(at(u + 1, v + 1), x - u as f32), y - v as f32)
    }
}

/// What lies far behind on the savanna, all the way round without a seam: fair
/// weather clouds, two rows of hills in the haze, thorn trees and dry grass.
/// `sun` is where the light comes from.
pub fn savanna(d: Vec3, sun: Vec3) -> Vec3 {
    let round = vec2(d.x, d.z).normalize_or(Vec2::X);
    // The seam of the angle lies behind the camera; what is wide has none.
    let a = (-round.y).atan2(-round.x);
    let el = d.y / vec2(d.x, d.z).length().max(1.0e-3);
    let n = |p: Vec3| crate::macaw::noise(vec2(p.x + 0.71 * p.z, p.y - 0.53 * p.z));
    let on = |k: f32, o: f32| n((round * k).extend(o));
    let glow = d.normalize().dot(sun.normalize()).max(0.0);
    // Blue above, pale and warm towards the ground.
    let mut c = vec3(0.86, 0.84, 0.78).lerp(vec3(0.52, 0.68, 0.86), smooth(0.0, 0.16, el)).lerp(vec3(0.20, 0.38, 0.68), smooth(0.10, 0.75, el));
    c += vec3(0.30, 0.22, 0.12) * glow.powi(6);
    if el > 0.0 {
        // Heaps of cloud with flat feet: rows of them, smaller towards the horizon.
        let at = round / (el + 0.055);
        let heap = |p: Vec2| {
            let (mut sum, mut k, mut much) = (0.0, 0.42, 1.0);
            for i in 0..6 {
                sum += much * n((p * k).extend(i as f32 * 5.3));
                (k, much) = (k * 2.13, much * 0.52);
            }
            sum
        };
        let here = heap(at);
        let lit = heap(at + vec2(sun.x, sun.z).normalize_or(Vec2::X) * 0.16);
        let much = smooth(0.10, 0.52, here) * smooth(0.012, 0.05, el);
        let shade = (0.55 + 1.1 * (here - lit)).clamp(0.0, 1.0);
        let white = vec3(0.56, 0.60, 0.68).lerp(vec3(1.10, 1.06, 0.99), shade);
        c = c.lerp(white.lerp(c, 0.45 * smooth(0.18, 0.02, el)), 0.92 * much);
    }
    let far = 0.050 + 0.026 * on(3.0, 1.0) + 0.012 * on(8.0, 2.0) + 0.003 * on(31.0, 2.5);
    c = c.lerp(vec3(0.47, 0.55, 0.64) * (1.0 + 0.10 * n(vec3(a * 40.0, el * 90.0, 4.0))), smooth(far + 0.0015, far - 0.0015, el));
    let near = 0.022 + 0.018 * on(4.0, 6.0) + 0.006 * on(15.0, 7.0) + 0.002 * on(60.0, 7.5);
    c = c.lerp(vec3(0.40, 0.42, 0.36) * (1.0 + 0.16 * n(vec3(a * 110.0, el * 260.0, 8.0))), smooth(near + 0.001, near - 0.001, el));
    // Thorn trees with flat crowns on forked stems, as many as go round.
    for (row, haze) in [(0.0f32, 0.60f32), (1.0, 0.32), (2.0, 0.06)] {
        let many = [104.0f32, 76.0, 52.0][row as usize];
        let step = std::f32::consts::TAU / many;
        let x = a / step + 0.37 * row;
        for i in (-3..=3).map(|k| x.floor() + k as f32) {
            let own = |o: f32| foreplay_fauna::shape::luck(i.rem_euclid(many) + 0.5, o + 7.0 * row);
            if own(1.0) < 0.60 {
                continue;
            }
            let tall = (0.026 + 0.015 * row) * (0.6 + 0.7 * own(2.0));
            let half = tall * (0.55 + 0.55 * own(3.0));
            let u = (x - i - own(4.0)) * step / half;
            if u.abs() > 1.3 || el > 1.4 * tall {
                continue;
            }
            let v = el / tall;
            let q = vec2(u * half, el);
            let rag = 0.30 * n((q * 260.0).extend(i)) + 0.22 * n((q * 620.0).extend(i)) + 0.14 * n((q * 1500.0).extend(i));
            // Two or three decks of leaves, one over another.
            let mut leaves = 0.0f32;
            let mut top = 0.0f32;
            for deck in 0..3 {
                let e = own(10.0 + deck as f32);
                let (mid, wide) = ((own(14.0 + deck as f32) - 0.5) * 0.9, 0.40 + 0.35 * e);
                let w = (u - mid) / wide;
                let high = 0.66 + 0.15 * deck as f32 * (0.6 + 0.6 * e) + 0.05 * w * w;
                let thick = 0.115 * (1.0f32 - w * w).max(0.0).sqrt();
                let is = smooth(0.030, -0.030, (v - high).abs() - thick * (1.0 + 1.3 * rag)) * smooth(1.0, 0.93, w.abs());
                if is > leaves {
                    (leaves, top) = (is, (v - high) / 0.115);
                }
            }
            let fork = (0.50 * (v - 0.22).max(0.0) + 0.02) * u.signum();
            let stem = smooth(0.050, 0.018, (u - fork).abs()) * smooth(0.80, 0.70, v) * smooth(-0.02, 0.0, v);
            let through = |k: Vec3| k.lerp(vec3(0.60, 0.64, 0.66), haze);
            c = c.lerp(through(vec3(0.115, 0.090, 0.062)), 0.95 * stem);
            c = c.lerp(through(vec3(0.150, 0.160, 0.070) * (0.85 + 0.40 * top + 1.2 * rag).max(0.25)), 0.94 * leaves);
        }
    }
    let bush = 0.006 + 0.011 * on(23.0, 5.0).max(0.0) + 0.004 * on(90.0, 6.0) + 0.0015 * on(400.0, 6.5);
    let leaf = vec3(0.185, 0.175, 0.090) * (1.0 + 0.6 * (0.6 * n(vec3(a * 150.0, el * 330.0, 9.0)) + 0.5 * n(vec3(a * 420.0, el * 800.0, 9.5))));
    c = c.lerp(leaf, smooth(bush + 0.0008, bush - 0.0008, el));
    let f = 1.0 / (0.02 - el.min(0.0));
    let grass = vec3(0.50, 0.385, 0.205) * (1.0 + 0.16 * n((round * 14.0).extend(f * 1.7)));
    c.lerp(grass, smooth(0.0015, -0.0015, el))
}
