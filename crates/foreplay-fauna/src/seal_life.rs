//! Bodies of true seals for games, and how they go. In the water a seal
//! swings its hind end from side to side, and its two hind flippers sweep in
//! turn, spread on the way in and folded on the way out; the fore ones lie in
//! their hollows and only steer. On land those hind flippers cannot be put
//! under it: it humps along on its belly, the hips drawn up to the chest and
//! the chest then thrown ahead.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::lids::Eyeball;
use crate::seal::{Coat, Kind, Paddle, Posture, dots};
use crate::sight::{FAR, Lids, MAMMAL, Opening};
use crate::shape::{luck as chance, nets};
use crate::swim::{Stroke, Swimmer};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// Where it bends, in shares of its line from the eyes to the tail: the chest,
/// which carries all, then back; and ahead of it the neck and the head.
const SPINE: [f32; 5] = [0.36, 0.53, 0.68, 0.81, 0.91];
const NECK: [f32; 3] = [0.27, 0.17, 0.075];
/// Its bones: the spine, the neck, then two in each flipper.
pub(crate) const FORE: usize = 8;
/// Where the second bone of a flipper begins, in shares of its length.
pub(crate) const BLADE: f32 = 0.42;

/// The body of one kind and how it is built, which everything here goes by.
#[derive(Clone, Debug)]
pub struct Frame {
    pub kind: Kind,
    pub(crate) plan: Posture,
    pub(crate) rest: Vec<Vec3>,
    /// Metres from between the eyes to the tail.
    pub(crate) long: f32,
}

impl Frame {
    #[must_use]
    pub fn new(kind: Kind) -> Self {
        let long = kind.trunk[kind.trunk.len() - 1][0];
        let plan = Posture::stretched(kind);
        let on_line = |t: &f32| vec3(-t * long, -kind.at(t * long)[2], 0.0);
        let mut rest: Vec<Vec3> = SPINE.iter().chain(&NECK).map(on_line).collect();
        for (o, b) in plan.oars.iter().zip(Self::blades(&kind)) {
            rest.push(o.root);
            rest.push(o.place(Vec3::X * BLADE * b.long));
        }
        let root = rest[0];
        let rest = rest.into_iter().map(|p| turned(p - root)).collect();
        Self {
            kind,
            plan,
            rest,
            long,
        }
    }

    fn blades(kind: &Kind) -> [Paddle; 4] {
        [kind.fore, kind.fore, kind.hind, kind.hind]
    }

    /// From the plan into the space of a game.
    fn set(&self, p: Vec3) -> Vec3 {
        turned(
            p - vec3(
                -SPINE[0] * self.long,
                -self.kind.at(SPINE[0] * self.long)[2],
                0.0,
            ),
        )
    }

    /// What a place on its skin hangs on.
    fn held(&self, p: Vec3) -> Held {
        let t = -p.x / self.long;
        let mut held = [0.0f32; 16];
        let mut left = 1.0;
        for (k, at) in NECK.iter().enumerate().rev() {
            let on = smooth(0.045, -0.045, t - at) * left;
            held[5 + k] = on;
            left -= on;
        }
        for k in (1..SPINE.len()).rev() {
            let on = smooth(-0.055, 0.055, t - SPINE[k]) * left;
            held[k] = on;
            left -= on;
        }
        held[0] = left;
        for (i, (o, b)) in self
            .plan
            .oars
            .iter()
            .zip(Self::blades(&self.kind))
            .enumerate()
        {
            let e = o.local(p);
            let on = smooth(0.35 * b.wide[1], 0.0, b.far(e)) * smooth(-0.30, 0.16, e.x / b.long);
            if on <= 0.0 {
                continue;
            }
            held.iter_mut().for_each(|h| *h *= 1.0 - on);
            let tip = smooth(BLADE - 0.18, BLADE + 0.22, e.x / b.long);
            held[FORE + 2 * i] += on * (1.0 - tip);
            held[FORE + 2 * i + 1] += on * tip;
        }
        let mut all: Vec<(usize, f32)> = held.into_iter().enumerate().collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f32 = all[..4].iter().map(|a| a.1).sum();
        let mut out = ([0u8; 4], [0.0f32; 4]);
        for (k, a) in all[..4].iter().enumerate() {
            out.0[k] = a.0 as u8;
            out.1[k] = a.1 / sum;
        }
        out
    }

    /// Its body, stretched out, some 80,000 triangles.
    #[must_use]
    pub fn grow(&self, coat: &Coat) -> Body {
        self.grown(coat, false)
    }

    /// With finer skin round the eyes, some 30,000 triangles more, or without.
    fn grown(&self, coat: &Coat, close: bool) -> Body {
        let kind = &self.kind;
        let plan = &self.plan;
        let size = self.long / 1.5;
        let mut c = Clay::default();
        let roots = (kind.roots)();
        let reach = kind.box_of_face();
        // Three patches of one skin: the face, the flippers, the rest.
        let low = reach[0] - vec3(0.0, 0.01, 0.0) * size;
        let high = reach[1];
        let in_face =
            |p: Vec3, less: f32| (p - low - less).min(high - less - p).min_element() > 0.0;
        let oars = &plan.oars;
        let blades = Self::blades(kind);
        let thick = |b: &Paddle| (b.thick[0] * 1.8).max(0.55 * b.arm[1]);
        let in_oar = |p: Vec3, less: f32| {
            oars.iter().zip(&blades).any(|(o, b)| {
                let q = o.local(p);
                q.x > 0.30 * b.long + less
                    && q.x < 1.08 * b.long - less
                    && q.y.abs() < b.wide[1] * 1.3 - less
                    && q.z.abs() < thick(b) - less
            })
        };
        let far = |p: Vec3| plan.far(p);
        let coarse = 0.0135 * size;
        let mut skins = vec![(nets(low, high, 0.0040 * size, &far), 0)];
        // Lids that move need an edge of their own.
        let half = Vec3::splat(kind.sight.ball * 1.5 * kind.mm + 0.006 * size);
        let lidded = [-1.0f32, 1.0].map(|s| kind.sight.at * kind.mm * vec3(1.0, 1.0, s)).into_iter().filter(|_| close);
        let near_eye = |p: Vec3, less: f32| lidded.clone().any(|at| (half - less - (p - at).abs()).min_element() > 0.0);
        let fine = kind.sight.open.min_element() / 10.0 * kind.mm;
        for at in lidded.clone() {
            skins.push((nets(at - half, at + half, fine, &far), 3));
        }
        let end = self.long + kind.hind.long * 0.6;
        let wide = kind
            .trunk
            .iter()
            .map(|r| r[1].max(r[2]))
            .fold(0.0, f32::max)
            * 1.25;
        // Flippers that stand out reach past the body.
        let wide = oars
            .iter()
            .zip(&blades)
            .map(|(o, b)| o.place(Vec3::X * 0.45 * b.long).z.abs() + b.wide[1])
            .fold(wide, f32::max);
        let deep =
            kind.trunk.iter().map(|r| r[3] + r[1]).fold(0.0, f32::max) + 0.35 * kind.fore.long;
        skins.push((
            nets(
                vec3(-end, -deep, -wide),
                vec3(high.x, high.y.max(wide - 0.05), wide),
                coarse,
                &far,
            ),
            1,
        ));
        for (o, b) in oars.iter().zip(&blades) {
            let half = vec3(0.40 * b.long, b.wide[1] * 1.3, thick(b));
            let mid = Vec3::X * 0.69 * b.long;
            let mut skin = nets(mid - half, mid + half, 0.0052 * size, &|q| {
                plan.far(o.place(q))
            });
            for (p, n) in skin.p.iter_mut().zip(&mut skin.n) {
                *n = o.square(*p, *n);
                *p = o.place(*p);
            }
            skins.push((skin, 2));
        }
        for (skin, which) in &skins {
            let first = c.body.vertices.len() as u32;
            for (&p, &n) in skin.p.iter().zip(&skin.n) {
                let (bones, weights) = self.held(p);
                let bare = kind.bare(p);
                let mut colour = coat.dye(kind, plan.rest(p));
                for (o, b) in oars.iter().zip(&blades) {
                    let e = o.local(p);
                    let on = smooth(0.022 * size, 0.005 * size, b.far(e))
                        * smooth(0.0, 0.55, e.x / b.long);
                    colour = colour.lerp(coat.flipper(), 0.86 * on);
                }
                colour = colour.lerp(vec3(0.030, 0.023, 0.019), 0.6 * dots(&roots, p / kind.mm));
                c.body.vertices.push(Vertex {
                    pos: self.set(p),
                    normal: turned(n),
                    colour,
                    rough: 0.52 - 0.28 * bare,
                    hair: 0.0,
                    grain: turned(plan.lie(p)),
                    loose: 0.0,
                    bones,
                    weights,
                });
            }
            for t in &skin.tris {
                let all = |f: &dyn Fn(Vec3) -> bool| t.iter().all(|&i| f(skin.p[i]));
                let hidden = *which == 1
                    && (all(&|p| in_face(p, 0.6 * coarse)) || all(&|p| in_oar(p, 0.5 * coarse)));
                let hidden = hidden || *which == 0 && all(&|p| near_eye(p, 1.5 * fine));
                if !hidden {
                    c.body.indices.extend(t.map(|i| first + i as u32));
                }
            }
        }
        self.claws(&mut c);
        self.bristles(&mut c);
        for s in [-1.0f32, 1.0] {
            let sight = &kind.sight;
            let side = vec3(1.0, 1.0, s);
            let at = self.set(sight.at * kind.mm * side);
            let ball = sight.ball * kind.mm;
            let from = c.body.indices.len();
            let grid: Vec<(Vec3, Vec3)> = (0..21 * 13)
                .map(|k| {
                    let (a, b) = ((k % 21) as f32 * TAU / 20.0, (k / 21) as f32 * PI / 12.0);
                    let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                    (at + n * ball, vec3(0.010, 0.007, 0.005))
                })
                .collect();
            let out = |k: usize| (grid[k].0 - at).normalize_or(Vec3::Y);
            c.sheet(20, 12, &grid, out, [0.05, 0.0], |_| HEAD);
            let gaze = turned(sight.axes()[2] * side);
            c.body.eyes.push(Eyeball {
                who: sight.who,
                bone: 7,
                at,
                gaze,
                up: (Vec3::Y - gaze * gaze.y).normalize(),
                radius: ball,
                indices: from..c.body.indices.len(),
            });
        }
        c.body.rest.clone_from(&self.rest);
        c.body
    }

    /// The same with eyes that look about and shut.
    #[must_use]
    pub fn grow_seeing(&self, coat: &Coat) -> (Body, Lids) {
        let mut body = self.grown(coat, true);
        let (sight, mm) = (&self.kind.sight, self.kind.mm);
        // Its left one.
        let left = vec3(1.0, 1.0, -1.0);
        let eye = Opening {
            head: 7,
            at: self.set(sight.at * mm * left),
            axes: sight.axes().map(|a| turned(a * left)),
            radius: sight.ball * mm,
            edge: &|a| sight.rim(a),
            lie: 1.0 + sight.lid / sight.ball,
            gives: FAR[1],
            parts: MAMMAL,
            carried: 0.0,
            third: false,
        };
        let lids = Lids::put_on(&mut body, &eye);
        (body, lids)
    }

    fn claws(&self, c: &mut Clay) {
        for (i, (o, b)) in self
            .plan
            .oars
            .iter()
            .zip(Self::blades(&self.kind))
            .enumerate()
        {
            for toe in b.clawed() {
                let tip = b.along(toe, b.nail);
                let way = (tip - b.along(toe, b.nail - 0.055)).normalize();
                let grid: Vec<(Vec3, Vec3)> = (0..7 * 6)
                    .map(|k| {
                        let (a, v) = ((k % 7) as f32 / 6.0 * TAU, (k / 7) as f32 / 5.0);
                        let r = 0.155 * (1.0 - v).powf(0.62);
                        let q = tip
                            + (way * (v - 0.10)
                                + vec3(-way.y, way.x, 0.0) * a.cos() * r * 0.62
                                + Vec3::Z * (0.10 + 0.06 * v - 0.24 * v * v + a.sin() * r))
                                * b.claw;
                        (
                            self.set(o.place(q)),
                            vec3(0.055, 0.045, 0.038).lerp(vec3(0.17, 0.14, 0.11), v * v),
                        )
                    })
                    .collect();
                let mid = (0..6).map(|k| grid[k].0).sum::<Vec3>() / 6.0;
                let end = grid[7 * 5].0;
                let out = |k: usize| {
                    let t = (k / 7) as f32 / 5.0;
                    (grid[k].0 - mid.lerp(end, t * 0.9)).normalize_or(Vec3::Y)
                };
                let bone = (FORE + 2 * i + 1) as u8;
                c.sheet(6, 5, &grid, out, [0.35, 0.0], |_| {
                    ([bone, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
                });
            }
        }
    }

    fn bristles(&self, c: &mut Clay) {
        let mut turn = 0.0f32;
        let luck = || {
            turn += 1.0;
            chance(turn * 0.37, 17.0)
        };
        self.kind.whiskers(luck, |line, thick| {
            let [a, b, d, e] = line.map(|p| self.set(p));
            let side = (b - a).cross(vec3(0.2, 0.3, 1.0)).normalize_or(Vec3::X) * thick * 1.5;
            let grid: Vec<(Vec3, Vec3)> = (0..8)
                .map(|k| {
                    let v = (k / 2) as f32 / 3.0;
                    let w = (1.0 - 0.85 * v) * if k % 2 == 0 { 1.0 } else { -1.0 };
                    (
                        [a, b, d, e][k / 2] + side * w,
                        self.kind.bristle * (0.72 + 0.28 * v),
                    )
                })
                .collect();
            c.sheet(1, 3, &grid, |_| Vec3::Y, [0.3, 0.0], |_| HEAD);
        });
    }
}

const HEAD: Held = ([7, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);

/// Ahead is +z in a game and left +x; in the plan they are +x and -z.
pub(crate) fn turned(v: Vec3) -> Vec3 {
    vec3(-v.z, v.y, v.x)
}

/// Pitch up, then to its left.
pub(crate) fn turn(up: f32, side: f32) -> Quat {
    Quat::from_rotation_y(side) * Quat::from_rotation_x(-up)
}

/// The bones, hung one from another.
pub(crate) struct Chain<'a> {
    pub rest: &'a [Vec3],
    pub joints: Vec<(Quat, Vec3)>,
}

impl Chain<'_> {
    pub fn hang(&mut self, from: usize, turn: Quat) {
        let (up, start) = self.joints[from];
        let at = start + up * (self.rest[self.joints.len()] - self.rest[from]);
        self.joints.push(((up * turn).normalize(), at));
    }

    pub fn done(self) -> Pose {
        Pose {
            joints: self.joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

/// One in the water.
#[derive(Clone, Debug)]
pub struct Diver {
    pub way: Swimmer,
    /// Where in a stroke it is.
    beat: f32,
    work: f32,
    nose: f32,
    was: f32,
}

impl Diver {
    #[must_use]
    pub fn new(frame: &Frame, at: Vec3, yaw: f32, time: f32) -> Self {
        let long = frame.long + frame.kind.hind.long;
        let stroke = Stroke {
            fast: 3.0 + 0.7 * long,
            slow: 0.7 + 0.25 * long,
            rate: 1.0,
            sweep: 0.0,
            lag: 0.0,
            row: 0.0,
            turn: 3.2 / long.max(1.0),
            rises: false,
        };
        Self {
            way: Swimmer::new(stroke, frame.rest.clone(), at, yaw, time),
            beat: time.fract(),
            work: 0.6,
            nose: 0.0,
            was: 0.0,
        }
    }

    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        self.way.step(dt, place, hurry);
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        let slow = self.way.stroke.slow;
        let go = (self.way.speed / slow).clamp(0.0, 4.0);
        // Long animals beat slowly.
        let quick = (1.7 / (1.0 + slow)).clamp(0.25, 1.0);
        self.beat = (self.beat + dt * quick * (0.35 + 0.75 * go)).fract();
        // Some strokes, then a glide, unless it hurries.
        let rest = smooth(0.1, 0.5, (self.way.time * 0.55).sin()) * f32::from(u8::from(!hurry));
        let work = smooth(0.1, 0.8, go) * (0.75 + 0.10 * go) * (1.0 - 0.85 * rest);
        self.work += (work - self.work) * soft(1.8);
        let climb = (self.way.tilt - self.was) / dt.max(1e-4);
        self.was = self.way.tilt;
        self.nose += (climb.clamp(-1.5, 1.5) - self.nose) * soft(4.0);
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let Swimmer {
            at,
            yaw,
            tilt,
            bend,
            time,
            ref rest,
            ..
        } = self.way;
        let wave = |late: f32| (self.beat * TAU - late).sin();
        let work = self.work;
        let lean = (-0.35 * bend).clamp(-0.8, 0.8) + 0.04 * (time * 0.6).sin();
        let trunk = Quat::from_rotation_y(yaw - 0.05 * work * wave(-0.4))
            * turn(tilt, 0.0)
            * Quat::from_rotation_z(lean);
        let mut c = Chain {
            rest,
            joints: vec![(trunk, at)],
        };
        for k in 1..5 {
            // The loins swing most, the hips a little later.
            let share = [0.0, 0.05, 0.14, 0.20, 0.20][k];
            let side = share * work * wave(0.55 * k as f32) - 0.10 * bend;
            c.hang(k - 1, turn(-0.09 * self.nose, side));
        }
        for k in 0..3 {
            let look = 0.05 * (time * 0.8 + 0.8 * k as f32).sin();
            let side = 0.12 * bend + look + 0.02 * work * wave(-0.4);
            c.hang(
                if k == 0 { 0 } else { 4 + k },
                turn(0.10 * self.nose + 0.01, side),
            );
        }
        for s in [1.0f32, -1.0] {
            // Against its side; out when it turns that way or stops.
            let slow = 1.0 - smooth(0.2, 0.8, self.way.speed / self.way.stroke.slow);
            let steer = (s * bend * 0.45).clamp(0.0, 0.6);
            let out = 0.28 * slow * (1.0 + 0.3 * (time * 1.4 + s).sin()) + steer;
            c.hang(
                0,
                Quat::from_rotation_z(s * 0.7 * out) * Quat::from_rotation_y(-s * out),
            );
            c.hang(c.joints.len() - 1, Quat::from_rotation_y(-s * 0.35 * out));
        }
        for s in [1.0f32, -1.0] {
            // They take turns: one sweeps in, spread, while the other is out.
            let own = wave(3.1);
            let side = 0.34 * work * own + s * 0.10 * (1.0 - work) - 0.14 * bend;
            let lift = 0.05 * s * work * wave(4.0) - 0.08 * self.nose;
            c.hang(4, turn(lift, side));
            let late = 0.42 * work * wave(3.9) * (1.0 + 0.45 * s * own.signum());
            c.hang(c.joints.len() - 1, turn(0.0, late));
        }
        c.done()
    }
}

/// One on the land, on its belly.
#[derive(Clone, Debug)]
pub struct Hauler {
    frame: Frame,
    /// Where its chest lies on the ground.
    pub at: Vec2,
    pub yaw: f32,
    /// Where it is in a hump, and how much it works at it.
    hump: f32,
    work: f32,
    bend: f32,
    pub time: f32,
}

impl Hauler {
    #[must_use]
    pub fn new(frame: &Frame, at: Vec2, yaw: f32, time: f32) -> Self {
        Self {
            frame: frame.clone(),
            at,
            yaw,
            hump: 0.0,
            work: 0.0,
            bend: 0.0,
            time,
        }
    }

    /// How far its hips are drawn up, 0 to 1, at a place in a hump: drawn up
    /// slowly, thrown out fast.
    fn drawn(hump: f32) -> f32 {
        if hump < 0.52 {
            smooth(0.0, 0.52, hump)
        } else {
            smooth(0.96, 0.52, hump)
        }
    }

    /// Metres it gains with one hump.
    #[must_use]
    pub fn gain(&self) -> f32 {
        0.21 * self.frame.long
    }

    /// Humps a second.
    fn quick(&self, hurry: bool) -> f32 {
        let small = (1.5 / self.frame.long).sqrt();
        small * if hurry { 2.0 } else { 1.15 }
    }

    pub fn step(&mut self, dt: f32, place: Vec2, hurry: bool) {
        self.time += dt;
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        let off = place - self.at;
        let far = off.length();
        let miss = (off.x.atan2(off.y) - self.yaw + PI).rem_euclid(TAU) - PI;
        let near = smooth(0.15, 0.7, far / self.frame.long);
        // It turns on its belly first.
        let go = near * smooth(1.5, 0.5, miss.abs());
        let quick = (1.6 * miss).clamp(-0.9, 0.9) * near;
        self.bend += (quick - self.bend) * soft(3.0);
        self.yaw += self.bend * dt;
        self.work += (go.max(0.35 * smooth(0.1, 0.5, self.bend.abs())) - self.work) * soft(2.5);
        // It rests between two humps, not in the middle of one.
        let was = self.hump;
        if go > 0.05 || self.hump > 0.0 {
            self.hump += dt * self.quick(hurry);
            if self.hump >= 1.0 {
                self.hump = if go > 0.05 { self.hump - 1.0 } else { 0.0 };
            }
        }
        // The chest goes ahead as the back is thrown straight.
        let ahead = |h: f32| smooth(0.50, 0.96, h);
        let step = (ahead(self.hump) - ahead(was)).max(0.0) * self.gain() * self.work;
        self.at += Vec2::from(self.yaw.sin_cos()) * step;
    }

    /// Lying or humping on the ground, whose height is asked at x and z.
    #[must_use]
    pub fn pose(&self, ground: impl Fn(Vec2) -> f32) -> Pose {
        let Frame {
            ref kind,
            ref rest,
            long,
            ..
        } = self.frame;
        let t = self.time;
        let drawn = Self::drawn(self.hump) * self.work;
        let throw = smooth(0.46, 0.62, self.hump) * smooth(0.98, 0.72, self.hump) * self.work;
        let ahead = Vec2::from(self.yaw.sin_cos());
        // Its bed: the slope under its chest and its hips.
        let hips = self.at - ahead * 0.40 * long;
        let slope = (ground(self.at) - ground(hips)).atan2(0.40 * long);
        let roll = {
            let left = vec2(ahead.y, -ahead.x);
            let wide = kind.at(SPINE[1] * long)[1];
            (ground(self.at + left * wide) - ground(self.at - left * wide)).atan2(2.0 * wide)
        };
        let trunk = Quat::from_rotation_y(self.yaw)
            * turn(slope + 0.10 * drawn + 0.16 * throw, 0.0)
            * Quat::from_rotation_z(roll + 0.03 * self.bend);
        let mut c = Chain {
            rest,
            joints: vec![(trunk, vec3(self.at.x, 0.0, self.at.y))],
        };
        // Up behind the chest, down to the hips: an arch.
        const ARCH: [f32; 5] = [0.0, -0.58, 0.72, 0.36, -0.38];
        for (k, arch) in ARCH.iter().enumerate().skip(1) {
            let flat = [0.0, 0.0, 0.0, 0.03, -0.05][k];
            c.hang(
                k - 1,
                turn(arch * drawn + flat - 0.06 * throw, -0.16 * self.bend),
            );
        }
        // The head is held up and stays level while the chest rocks.
        let watch = 1.0 - 0.5 * self.work;
        for k in 0..3 {
            let up = [0.20, 0.26, -0.40][k] - [0.05, 0.05, 0.06][k] * (drawn + 1.6 * throw);
            let look = watch * [0.10, 0.14, 0.18][k] * (0.31 * t + 0.4 * (0.83 * t).sin()).sin();
            let breath = 0.010 * (t * 1.5).sin();
            c.hang(
                if k == 0 { 0 } else { 4 + k },
                turn(up + breath, look + 0.10 * self.bend),
            );
        }
        for s in [1.0f32, -1.0] {
            // Reached out as the chest flies, then pulled back under load.
            let reach = self.work * (0.75 * throw + 0.25) - 0.25 * drawn;
            let out = 0.35 + 0.15 * self.work;
            c.hang(
                0,
                Quat::from_rotation_z(s * out) * Quat::from_rotation_y(-s * (0.35 + 0.9 * reach)),
            );
            c.hang(c.joints.len() - 1, Quat::from_rotation_y(-s * 0.3 * reach));
        }
        for s in [1.0f32, -1.0] {
            // Pressed together and held clear of the ground.
            let idle = 0.05 * (0.9 * t + s).sin();
            c.hang(4, turn(0.0, s * (0.02 + idle)));
            let lift = -0.22 - 0.10 * (0.7 * t).sin() - 0.25 * drawn;
            c.hang(c.joints.len() - 1, turn(lift, s * idle));
        }
        // Down on the ground with whatever lies lowest.
        let mut lift = f32::MIN;
        for (k, s) in SPINE.iter().enumerate() {
            let (q, p) = c.joints[k];
            let next = SPINE.get(k + 1).map_or(1.0, |n| 0.5 * (n + s));
            for at in [*s, next] {
                let [high, _, low] = kind.at(at * long);
                let own = vec3(
                    0.0,
                    kind.at(s * long)[2] - low - 0.96 * high,
                    (s - at) * long,
                );
                let p = p + q * own;
                lift = lift.max(ground(vec2(p.x, p.z)) - p.y);
            }
        }
        for j in &mut c.joints {
            j.1.y += lift;
        }
        c.done()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elephant_seal::{BULL, COW, FAWN, PUP, SCARRED, SLEEK};
    use crate::seal::{HARBOUR, SILVER};

    #[test]
    fn its_body_is_whole() {
        for (kind, coat) in [
            (HARBOUR, SILVER),
            (BULL, SCARRED),
            (COW, FAWN),
            (PUP, SLEEK),
        ] {
            let frame = Frame::new(kind);
            let body = frame.grow(&coat);
            let pose = Diver::new(&frame, Vec3::ZERO, 0.0, 0.0).pose();
            crate::swim::look_over(
                &body,
                &pose,
                frame.long + kind.reach[1].x * kind.mm + kind.hind.long * 0.93,
            );
            assert_eq!(body.eyes.len(), 2);
        }
    }

    #[test]
    fn it_swims_to_its_places() {
        for kind in [HARBOUR, COW, BULL, PUP] {
            let frame = Frame::new(kind);
            let mut one = Diver::new(&frame, vec3(1.0, 0.0, 1.0), 2.0, 0.3);
            for place in [vec3(12.0, 1.0, 0.0), vec3(-9.0, -3.0, -11.0)] {
                let mut near = f32::MAX;
                for i in 0..60 * 60 {
                    let was = one.pose().joints;
                    one.step(1.0 / 60.0, place, i < 600);
                    for (a, b) in was.iter().zip(one.pose().joints) {
                        assert!(b.1.is_finite() && a.1.distance(b.1) < 0.25, "it jumped");
                    }
                    near = near.min(one.way.at.distance(place));
                }
                assert!(near < 1.5, "{near} m from its place");
            }
        }
    }

    #[test]
    fn it_humps_over_the_land_and_lies_on_it() {
        let ground = |p: Vec2| 0.10 * (0.7 * p.x).sin() + 0.08 * (0.9 * p.y).cos();
        for kind in [HARBOUR, COW, BULL, PUP] {
            let frame = Frame::new(kind);
            let mut one = Hauler::new(&frame, vec2(0.0, 0.0), 1.0, 0.0);
            let place = vec2(-3.0, 5.0);
            for i in 0..60 * 60 {
                let was = one.pose(ground).joints;
                let at = one.at;
                one.step(1.0 / 60.0, place, i > 900);
                let now = one.pose(ground).joints;
                // Never back, and no jumps.
                let ahead = Vec2::from(one.yaw.sin_cos());
                assert!((one.at - at).dot(ahead) > -1e-4);
                for (k, (a, b)) in was.iter().zip(&now).enumerate() {
                    assert!(
                        b.1.is_finite() && a.1.distance(b.1) < 0.09,
                        "bone {k} jumped at {i}"
                    );
                }
                // Chest and belly stay above the ground, and not far above.
                let low = now[..5]
                    .iter()
                    .map(|j| j.1.y - ground(vec2(j.1.x, j.1.z)))
                    .fold(f32::MAX, f32::min);
                assert!((0.0..0.5 * frame.long).contains(&low), "{low}");
            }
            assert!(
                one.at.distance(place) < 0.5 * frame.long,
                "it came to {}",
                one.at
            );
        }
    }
}
