//! Lids and balls that move: what every head has in common, whichever way it is grown. The
//! four-legged animals hang them on their [`Plan`](crate::Plan::with_lids), all others wear
//! [`Lids`].

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Glance, Pose};
use crate::jaws::{ALONG, Apart};
use crate::slits::{REACHES, within};
use bevy_math::{Quat, Vec2, Vec3, vec3};

/// Bones for each eye's lids: the upper, the lower, and one that goes half as far as the one
/// that goes furthest. Skin that is blended between two places far apart would cut through
/// the ball.
pub(crate) const LIDS: usize = 3;

/// Bones for the two balls and what is over them: the left and the right ball, then the left
/// and the right brow. The lids come right after.
pub(crate) const SOCKETS: usize = 4;

/// How much of the way to each other the upper and the lower lid goes: in mammals the upper
/// one does most of it.
pub(crate) const MAMMAL: [f32; 2] = [0.75, 0.25];

/// Both alike, as in a manatee, whose one ring of muscle draws the opening shut to a small
/// round point ("Description of Uniquely Devised Extrinsic Ocular Musculature in the Florida
/// Manatee", four animals). That dolphins, whales and turtles do so too is a guess.
pub(crate) const RING: [f32; 2] = [0.5, 0.5];

/// How far the lids and all that is round the ball go with the gaze of a dolphin or a whale,
/// in radii of the ball at a turn of one radian: that they do is seen, how far is a guess.
pub(crate) const CARRIED: f32 = 0.45;

/// Crocodiles and alligators shut the eye from below; the upper lid, with a plate of bone in
/// it, only sinks a little as the ball is drawn in.
pub(crate) const CROC: [f32; 2] = [0.08, 0.92];

/// How far the ball sinks into its socket behind thin shut lids, in its radii.
const SINKS: f32 = 0.05;

/// How much of the way of a thick lid over the ball is a roll.
const ROLLS: f32 = 0.35;

/// Lids that lie in the shape of the head itself: how far out over the ball their edges slide,
/// and how far the ball sinks behind them, in its radii.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Thick {
    over: f32,
    sinks: f32,
}

/// Those of an elephant or a hippopotamus.
pub(crate) const HEAVY: Thick = Thick { over: 1.45, sinks: 0.35 };
/// Those of a crocodile, which draws its eye in.
pub(crate) const DRAWN: Thick = Thick { over: 1.20, sinks: 0.45 };
const FINE: Thick = Thick { over: 1.12, sinks: 0.35 };

/// How far the upper lid goes up in fright, and with a brow at its highest.
const STARE: f32 = 0.16;
const LIFTS: f32 = 0.14;

/// How far the inner end of the upper lid goes up with the brow.
const SLANTS: f32 = 0.45;

/// How much of the way of the eye the lower lid goes along up and down.
const FOLLOWS: f32 = 0.4;

/// How far the lids are drawn together over an open mouth, at its widest.
const SQUINT: [f32; 2] = [0.50, 0.30];

/// How far the skin over the ball goes along with the lids, in radii of the ball.
const LIDS_WIDE: f32 = 2.6;

/// The lids of a head whose slit is far longer than the ball is wide lie in its own shape;
/// this says how far beside the slit a place is, along it and across, in radii of the ball.
pub(crate) type Beside<'a> = &'a dyn Fn(f32, f32) -> f32;

/// Beyond this from the slit the skin of an elephant or of finer lids stays where it is.
pub(crate) const FAR: [f32; 2] = [2.2, 1.35];

/// How much of the skin at `d` goes with each bone of the lids over it. `d` is from the
/// middle of the ball, in its radii: along the slit to the nose, across it, and out. `apart`
/// tells how far apart the lids are, `most` how far at most, and `x` where along the slit to
/// ask.
pub(crate) fn shares(d: Vec3, x: f32, apart: &Apart, most: f32, parts: [f32; 2], beside: Option<(Beside, f32)>) -> [f32; LIDS] {
    let near = beside.map_or_else(|| smooth(LIDS_WIDE, 1.15, d.length()), |(beside, wide)| smooth(wide, 0.26 * wide, beside(d.x, d.y)));
    let reach = if beside.is_some() { REACHES * 1.6 } else { LIDS_WIDE };
    if d.z <= -0.3 || d.length() >= reach || near <= 0.0 {
        return [0.0; LIDS];
    }
    let along = if beside.is_some() { (x / REACHES).clamp(-1.0, 1.0) } else { d.normalize_or(Vec3::Z).x };
    let (at, last) = ((0.5 + 0.5 * along) * (ALONG - 1) as f32, ALONG - 2);
    let i = (at as usize).min(last);
    let [low, high] = [0, 1].map(|n| apart[i][n] + (apart[i + 1][n] - apart[i][n]) * (at - i as f32));
    // The lids are further apart in the middle than at the corners, and meet everywhere at
    // once. All of that at the slit, less and less where they go over into brow and cheek.
    let turn = f32::atan2(d.y, d.z);
    let above = turn > 0.5 * (low + high);
    let mut far = (high - low) / most * near;
    if beside.is_some() {
        // What lies between the lids does not go beyond the line on which they meet.
        let meet = low + parts[1] * (high - low);
        let (part, way) = if above { (parts[0], turn - meet) } else { (parts[1], meet - turn) };
        far = far.min((way / (part * most)).max(0.0));
    }
    let (own, long) = if above { (0, parts[0] >= parts[1]) } else { (1, parts[1] > parts[0]) };
    let mut all = [0.0; LIDS];
    if !long {
        all[own] = far;
    } else if far > 0.5 {
        (all[own], all[2]) = (2.0 * far - 1.0, 2.0 - 2.0 * far);
    } else {
        all[2] = 2.0 * far;
    }
    all
}

/// One eye, as far as it moves.
pub(crate) struct Sight {
    /// Along the slit to the nose, across it, and out, on the resting head.
    pub axes: [Vec3; 3],
    pub radius: f32,
    /// How far apart its lids are at most, in radians.
    pub slit: f32,
    pub parts: [f32; 2],
    pub thick: Option<Thick>,
    /// Whether the brow goes up at its inner end only, as in dogs, or all of it.
    pub inner: bool,
    /// How far all of it goes along with the gaze, in radii of the ball.
    pub carried: f32,
}

impl Sight {
    /// How the ball and the three bones of its lids stand: a turn, and how far each is moved,
    /// in the space of the resting head. `side` is 1 on the left and -1 on the right, `wide`
    /// how far the mouth is open, `level` how far the ball rolls about its gaze.
    pub(crate) fn moves(&self, side: f32, glance: &Glance, wide: f32, level: f32) -> [(Quat, Vec3); 1 + LIDS] {
        let [nose, up, gaze] = self.axes;
        let across = nose * side;
        let right = side < 0.0;
        let shut = glance.shut[usize::from(right)];
        let looks = glance.looks + if right { glance.apart } else { Vec2::ZERO };
        let sinks = self.thick.map_or(SINKS, |t| t.sinks) * self.radius * shut.min(1.0);
        let ball = Quat::from_axis_angle(up, looks.x) * Quat::from_axis_angle(across, looks.y) * Quat::from_axis_angle(gaze, level);
        // The upper lid goes up and down with the ball as long as it is open.
        let open = 1.0 - shut.min(1.0);
        let [part, other] = self.parts;
        let upper = -(part * self.slit * shut).max(SQUINT[0] * wide) + open * (looks.y + STARE * glance.wide + LIFTS * glance.brow);
        let lower = (other * self.slit * shut).max(SQUINT[1] * wide) + open * FOLLOWS * looks.y;
        let high = part >= other;
        let lid = |by: f32, top: bool| {
            // The inner part of the upper lid goes up with the brow.
            let askew = if top && self.inner { -side * SLANTS * open * glance.brow } else { 0.0 };
            // Thick lids slide over the ball more than they roll: turned as far as they go
            // they would show their undersides.
            let (rolls, thick) = self.thick.map_or((1.0, 1.0), |t| (ROLLS, t.over));
            let edge = Quat::from_axis_angle(across, if top { 0.5 } else { -0.5 } * self.slit) * gaze * thick * self.radius;
            let slides = Quat::from_axis_angle(across, by) * edge - Quat::from_axis_angle(across, by * rolls) * edge;
            (Quat::from_axis_angle(gaze, askew) * Quat::from_axis_angle(across, by * rolls), slides)
        };
        let goes = (ball * gaze - gaze) * self.carried * self.radius;
        [(ball, -gaze * sinks), lid(upper, true), lid(lower, false), lid(0.5 * if high { upper } else { lower }, high)].map(|(turn, by)| (turn, by + goes))
    }
}

/// Eyes that move in a head of any kind: the last ten bones of its body.
#[derive(Clone, Debug)]
pub struct Lids {
    head: usize,
    first: usize,
    eyes: [Eye; 2],
    parts: [f32; 2],
    apart: Apart,
    slit: f32,
    carried: f32,
    gives: f32,
    over: f32,
    /// Whether the slit is round the middle of the ball, as in an [`Opening`].
    round: bool,
    /// Whether it has third lids, on the bones where others have their brows.
    third: bool,
}

/// Eyes of a body that is grown without them moving: see [`Lids::put_on`].
pub(crate) struct Opening<'a> {
    /// The bone of its head.
    pub head: usize,
    /// The left eye: its middle, its axes as in [`Sight`] and its radius.
    pub at: Vec3,
    pub axes: [Vec3; 3],
    pub radius: f32,
    /// How far out the lids leave it open, in its radii: 0 is towards the nose, a quarter turn
    /// is up.
    pub edge: &'a dyn Fn(f32) -> f32,
    /// How far out over the ball they lie, and how far beside them the skin gives way, in its
    /// radii.
    pub lie: f32,
    pub gives: f32,
    pub parts: [f32; 2],
    pub carried: f32,
    pub third: bool,
}

#[derive(Clone, Copy, Debug)]
struct Eye {
    at: Vec3,
    axes: [Vec3; 3],
    radius: f32,
    /// The middle of the ball itself, about which it turns.
    ball: Vec3,
}

impl Lids {
    /// Makes the eyes of a whole grown body move; its bones for them come after all others.
    /// Hand a [`Glance`] and every pose to [`Lids::glances`] from then on.
    pub(crate) fn put_on(body: &mut Body, eye: &Opening) -> Self {
        let beside = |x: f32, y: f32| x.hypot(y) - eye.lie * (eye.edge)(y.atan2(x));
        let far = |p: Vec3| p.distance(eye.at) - (eye.lie + 0.02) * eye.radius;
        let first = body.rest.len();
        let mut own = Self::new([eye.head, first], (eye.at, eye.axes, eye.radius), |p| vec3(-p.x, p.y, p.z), eye.parts, &beside, &far);
        (own.carried, own.gives, own.over, own.round, own.third) = (eye.carried, eye.gives, eye.lie.max(FINE.over), true, eye.third);
        let mut balls = vec![false; body.vertices.len()];
        for e in &mut body.eyes {
            let right = own.eyes[1].at.distance(e.at) < own.eyes[0].at.distance(e.at);
            own.eyes[usize::from(right)].ball = e.at;
            e.bone = own.ball(right);
            for &i in &body.indices[e.indices.clone()] {
                balls[i as usize] = true;
                (body.vertices[i as usize].bones, body.vertices[i as usize].weights) = ([e.bone as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
            }
        }
        for (v, ball) in body.vertices.iter_mut().zip(balls) {
            if !ball {
                own.held(v, &beside);
            }
        }
        if own.third {
            for (k, e) in own.eyes.iter().enumerate() {
                third::grow(body, (e.at, e.radius, 0.35 + 0.65 * eye.lie), e.axes, (first + 2 + k) as u8);
            }
        }
        body.rest.extend(own.rest());
        own
    }

    /// Adds its eyes to a pose of the body, which knows nothing of them; `rest` is
    /// [`Body::rest`].
    pub fn glances(&self, pose: &mut Pose, rest: &[Vec3], glance: &Glance) {
        self.sees(&mut pose.joints, rest[self.head], glance);
    }

    /// For the head on bone `head`, after `first` other bones. The left eye: its middle, its
    /// axes as in [`Sight`] and its radius; the right one is `mirrored`. `beside` as above,
    /// and `far` how far the skin of the resting body is, inside less than 0.
    pub(crate) fn new([head, first]: [usize; 2], (at, axes, radius): (Vec3, [Vec3; 3], f32), mirrored: impl Fn(Vec3) -> Vec3, parts: [f32; 2], beside: Beside, far: &dyn Fn(Vec3) -> f32) -> Self {
        let left = Eye { at, axes, radius, ball: at };
        let zero = mirrored(Vec3::ZERO);
        let right = Eye { at: mirrored(at), axes: axes.map(|a| mirrored(a) - zero), radius, ball: mirrored(at) };
        let [nose, up, out] = axes;
        let apart = crate::slits::apart(beside, &|d| far(at + (nose * d.x + up * d.y + out * d.z) * radius));
        let slit = apart.iter().map(|e| e[1] - e[0]).fold(0.0, f32::max);
        Self { head, first, eyes: [left, right], parts, apart, slit, carried: 0.0, gives: FAR[1], over: FINE.over, round: false, third: false }
    }

    /// The bone of the left or the right ball.
    pub(crate) fn ball(&self, right: bool) -> usize {
        self.first + usize::from(right)
    }

    /// Hands the skin round the eyes to them: `body` has its skin and nothing else yet.
    pub(crate) fn wear(&self, body: &mut Body, beside: Beside) {
        body.vertices.iter_mut().for_each(|v| self.held(v, beside));
    }

    fn held(&self, v: &mut Vertex, beside: Beside) {
        let k = usize::from(v.pos.distance(self.eyes[1].at) < v.pos.distance(self.eyes[0].at));
        let Eye { at, axes: [nose, up, out], radius, .. } = self.eyes[k];
        let d = (v.pos - at) / radius;
        if d.length() > 6.0 {
            return;
        }
        let d = vec3(d.dot(nose), d.dot(up), d.dot(out));
        // The skin beyond the edge goes as far as the edge does on the way to the middle, or it
        // would fold beside the corners.
        let x = if self.round { d.x * (1.0 - (beside(d.x, d.y) / d.x.hypot(d.y).max(1e-3)).clamp(0.0, 1.0)) } else { d.x };
        let much = shares(d, x, &self.apart, self.slit, self.parts, Some((beside, self.gives)));
        let sinks = if d.z > 0.0 && d.length() < REACHES { within(beside(d.x, d.y)) } else { 0.0 };
        let much = much.map(|w| w * (1.0 - sinks));
        let sum = much.iter().sum::<f32>() + sinks;
        // Both sides' brows leave the middle of the forehead where it is.
        let [l, r] = [self.eyes[0].at, self.eyes[1].at];
        let off = (v.pos - 0.5 * (l + r)).dot((l - r).normalize_or_zero()).abs() / radius;
        let brow = if self.third { 0.0 } else { 1.0 } * brows(d + Vec3::X * BROW[0]) * smooth(0.0, 0.7, off) * (1.0 - sum);
        let sum = sum + brow;
        let skull: f32 = v.bones.iter().zip(v.weights).filter(|(b, _)| usize::from(**b) == self.head).map(|(_, w)| w).sum();
        if sum <= 0.0 || skull <= 0.0 {
            return;
        }
        let mut all: Vec<(u8, f32)> = v.bones.iter().zip(v.weights).map(|(&b, w)| (b, if usize::from(b) == self.head { w * (1.0 - sum) } else { w })).collect();
        all.extend(much.iter().enumerate().map(|(n, w)| ((self.first + SOCKETS + LIDS * k + n) as u8, skull * w)));
        all.extend([((self.first + 2 + k) as u8, skull * brow), (self.ball(k == 1) as u8, skull * sinks)]);
        v.held(all);
    }

    /// Where its bones start on the resting body.
    pub(crate) fn rest(&self) -> [Vec3; SOCKETS + 2 * LIDS] {
        let [l, r] = [self.eyes[0].at, self.eyes[1].at];
        [self.eyes[0].ball, self.eyes[1].ball, l, r, l, l, l, r, r, r]
    }

    /// Adds them to a pose of all the other bones; `rest` is where the head starts at rest.
    pub(crate) fn sees(&self, joints: &mut Vec<(Quat, Vec3)>, rest: Vec3, glance: &Glance) {
        let (turn, start) = joints[self.head];
        joints.truncate(self.first);
        joints.resize(self.first + SOCKETS + 2 * LIDS, (turn, start));
        for (k, (eye, side)) in self.eyes.iter().zip([1.0, -1.0]).enumerate() {
            let sight = Sight { axes: eye.axes, radius: eye.radius, slit: self.slit, parts: self.parts, thick: Some(Thick { over: self.over, ..FINE }), inner: false, carried: self.carried };
            let place = |by: Vec3| start + turn * (eye.at - rest + by);
            let [ball, lids @ ..] = sight.moves(side, glance, 0.0, 0.0);
            joints[self.first + k] = (turn * ball.0, place(ball.1 + eye.ball - eye.at));
            let [_, up, out] = eye.axes;
            joints[self.first + 2 + k] = if self.third {
                (turn * third::turn(eye.axes, glance.third), place(ball.1))
            } else {
                (turn, place((up + 0.45 * out) * 0.8 * eye.radius * glance.brow))
            };
            for (n, (by, to)) in lids.into_iter().enumerate() {
                joints[self.first + SOCKETS + LIDS * k + n] = (turn * by, place(to));
            }
        }
    }
}

/// Where the brow's muscle takes hold, how wide it reaches along, up and down, and how far it
/// goes, all in radii of the ball: to the nose, up, and out.
pub(crate) const BROW: [f32; 2] = [0.55, 1.75];
const BROW_WIDE: Vec3 = vec3(2.0, 2.8, 2.0);
pub(crate) const BROW_GOES: Vec3 = vec3(0.25, 1.1, 0.7);

/// How far the skin at a place goes with the brow over an eye: most over the inner corner, and
/// on into the forehead further than sideways.
pub(crate) fn brows(d: Vec3) -> f32 {
    if d.z < -1.5 || d.length() > 5.0 {
        return 0.0;
    }
    let (x, y) = (d.x - BROW[0], d.y - BROW[1]);
    let wide = if y > 0.0 { BROW_WIDE.y } else { BROW_WIDE.z };
    let far = (x / BROW_WIDE.x).hypot(y / wide);
    smooth(1.0, 0.0, far) * smooth(0.0, 0.8, d.y)
}

/// The third lid of a crocodile: a skin that lies folded in the lower front of the socket and
/// sweeps back over the ball.
pub(crate) mod third {
    use super::*;

    /// How far round the ball it lies away, how far out over it, and how wide it is: half the
    /// angle it spans.
    const AWAY: f32 = 2.0;
    pub(crate) const OVER: f32 = 1.125;
    const WIDE: f32 = 1.12;

    /// It comes from the nose and from below.
    fn about([nose, up, out]: [Vec3; 3]) -> Vec3 {
        out.cross((nose * 0.88 - up * 0.47).normalize())
    }

    /// The turn that brings it `far` over the ball, 0 to 1.
    pub(crate) fn turn(axes: [Vec3; 3], far: f32) -> Quat {
        Quat::from_axis_angle(about(axes), -AWAY * far)
    }

    /// Adds the one of the eye `at` on its bone, folded away.
    pub(crate) fn grow(body: &mut Body, (at, radius, over): (Vec3, f32, f32), axes: [Vec3; 3], bone: u8) {
        const ROUND: u32 = 28;
        const RINGS: u32 = 12;
        let away = Quat::from_axis_angle(about(axes), AWAY);
        let [nose, up, out] = axes;
        let first = body.vertices.len() as u32;
        for i in 0..=RINGS {
            for k in 0..ROUND {
                let (sin, cos) = (WIDE * i as f32 / RINGS as f32).sin_cos();
                let (s, c) = (k as f32 / ROUND as f32 * std::f32::consts::TAU).sin_cos();
                let n = away * (out * cos + (nose * c + up * s) * sin);
                body.vertices.push(Vertex {
                    pos: at + n * radius * over,
                    normal: n,
                    colour: vec3(0.105, 0.125, 0.118),
                    rough: 0.16,
                    hair: 0.0,
                    grain: away * up,
                    loose: 0.0,
                    bones: [bone, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
        let round = nose.cross(up).dot(out) > 0.0;
        for i in 0..RINGS {
            for k in 0..ROUND {
                let (a, b) = (first + i * ROUND + k, first + i * ROUND + (k + 1) % ROUND);
                let (c, d) = (a + ROUND, b + ROUND);
                body.indices.extend(if round { [a, c, b, b, c, d] } else { [a, b, c, b, d, c] });
            }
        }
    }
}
