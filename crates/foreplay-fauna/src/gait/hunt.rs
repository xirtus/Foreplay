//! One animal takes hold of another: paws and teeth that stay where they were
//! put, and a body that is knocked over by the weight that hits it.
//!
//! What is worked out: whether it falls. A body that is pushed at a speed `v` comes
//! to rest over a point `v * sqrt(height / g)` further on; when its feet
//! cannot get there, it falls, at the rate of a pole that tips over.
//!
//! Guessed: how far a step to catch itself goes, how fast its legs give, how it
//! kicks, how far behind its paws a cat hangs, and how often one that eats pulls.

use super::solid::{Ball, Of};
use super::*;

const G: f32 = 9.81;
/// How fast a body that is in another one comes out of it, in the speed of a jump of a leg's length.
const PUSH: f32 = 2.0;

/// Where one animal can be held by another. See [`Walker::on`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Top of the shoulders.
    Withers,
    Shoulder,
    Flank,
    /// Top and side of the hips.
    Rump,
    /// Side of the neck, half way up.
    Neck,
    /// Behind the ears.
    Nape,
    Throat,
    /// Behind the last rib, low down, where it is opened.
    Belly,
}

pub(super) const PARTS: usize = 8;

/// The skin at each [`Part`], left and then right, on the bone below it.
pub(super) type Spots = [[(usize, Vec3); 2]; PARTS];

/// Finds the skin of an animal as it was drawn.
pub(super) fn spots(plan: &Plan) -> Spots {
    let b = &plan.bones;
    let mid = |k: usize, t: f32| b[k].head.lerp(b[k].tail, t).with_x(0.0);
    let top = |i: usize| b[plan.legs[i].upper].head.with_x(0.0);
    let of = |part: Part| match part {
        Part::Withers => (bone::CHEST, top(0), vec3(0.25, 1.0, 0.0)),
        Part::Shoulder => (bone::CHEST, top(0), vec3(1.0, 0.15, 0.0)),
        Part::Flank => (bone::LOIN, mid(bone::LOIN, 0.6), vec3(1.0, 0.1, 0.0)),
        Part::Rump => (bone::PELVIS, mid(bone::PELVIS, 0.3), vec3(0.7, 0.8, 0.0)),
        Part::Neck => (bone::NECK, mid(bone::NECK, 0.6), vec3(1.0, 0.2, 0.0)),
        Part::Nape => (bone::NAPE, mid(bone::NAPE, 0.6), vec3(0.2, 1.0, -0.6)),
        Part::Throat => (bone::NAPE, mid(bone::NAPE, 0.35), vec3(0.2, -1.0, 0.7)),
        Part::Belly => (bone::LOIN, mid(bone::LOIN, 0.75), vec3(0.6, -0.8, 0.0)),
    };
    let all = [Part::Withers, Part::Shoulder, Part::Flank, Part::Rump, Part::Neck, Part::Nape, Part::Throat, Part::Belly];
    all.map(|part| {
        let (k, from, way) = of(part);
        [1.0, -1.0].map(|side| {
            let way = (way * vec3(side, 1.0, 1.0)).normalize();
            let mut p = from;
            for _ in 0..60 {
                let d = crate::flesh::field(&plan.flesh, p);
                p -= way * d.clamp(-0.05, 0.05) * plan.hip;
            }
            // Flesh that was not where it was looked for.
            if p.distance(from) > 0.6 * plan.hip {
                p = from + way * 0.15 * plan.hip;
            }
            (k, p - b[k].head)
        })
    })
}

/// A leg that stands there.
fn shank(foot: Vec3, h: f32) -> impl Iterator<Item = Ball> + Clone {
    [0.06, 0.18, 0.32].into_iter().map(move |up| Ball { at: foot + Vec3::Y * up * h, wide: 0.055 * h, of: Of::Shank })
}

impl Trunk {
    /// The balls of what does not give way: the trunk and the thighs, and the `neck` of one
    /// that is not dragged by it.
    fn solid(&self, neck: bool) -> solid::Bulk {
        self.bulk.map(|b| if matches!(b.of, Of::Trunk | Of::Limb) || neck && b.of == Of::Neck { b } else { Ball::default() })
    }

    /// Where to go instead of `goal`, so that the balls of a body that goes along are not in
    /// this trunk. It gives way to the side where it is, or over it, never under it.
    fn clears<const N: usize>(&self, mut goal: Vec3, now: Vec3, own: impl Fn(Vec3) -> [(Vec3, f32); N]) -> Vec3 {
        let [a, b] = self.ends;
        let line = b - a;
        // The nearest place in it, and how thick it is there: less towards the neck.
        let nearest = |p: Vec3| {
            let part = ((p - a).dot(line) / line.length_squared().max(1e-6)).clamp(0.0, 1.0);
            (a + line * part, self.thick * (1.0 - 0.35 * ((part - 0.6) / 0.4).max(0.0)))
        };
        let side = Vec3::Y.cross(line.with_y(0.0).normalize_or(Vec3::Z));
        // On its side, the legs are on the other one.
        let side = side * if self.back.length() > 0.3 { self.back.dot(side) } else { (now - a).dot(side) }.signum();
        for _ in 0..8 {
            let deepest = own(goal)
                .map(|(p, wide)| {
                    let (middle, thick) = nearest(p);
                    let off = p - middle;
                    let out = off.dot(side);
                    // Already through to the other side: back again.
                    let way = (side * out.max(0.25 * self.thick) + Vec3::Y * off.y.max(0.0)).normalize_or(side);
                    let deep = if out < 0.0 && off.y < thick { thick + wide - out } else { thick + wide - off.length() };
                    (deep, way)
                })
                .into_iter()
                .fold((0.0, Vec3::ZERO), |a, b| if b.0 > a.0 { b } else { a });
            if deepest.0 < 1e-3 {
                break;
            }
            goal += deepest.1 * deepest.0.min(0.5 * self.thick);
        }
        goal
    }
}

/// The trunk of an animal, for others to keep out of.
#[derive(Clone, Copy, Debug)]
pub struct Trunk {
    /// From its hips to its neck.
    pub ends: [Vec3; 2],
    /// Half its thickness along the ground.
    pub thick: f32,
    /// Where its back is, along the ground: nothing while it stands, 1 long when
    /// it lies on its side.
    pub back: Vec3,
    /// What it weighs, in kilograms.
    pub mass: f32,
    /// All of its body.
    pub(super) bulk: solid::Bulk,
}

/// What an animal holds on to.
#[derive(Clone, Copy, Debug)]
pub(super) struct Grip {
    /// How far ahead of its hips its hind feet land.
    ahead: Vec3,
    pub paws: [Vec3; 2],
    pub bite: Vec3,
    /// How fast what it holds moves.
    drift: Vec3,
    /// Since it was told so last, and since it took hold.
    pub told: f32,
    pub since: f32,
    eats: bool,
    /// Which way it came to its meal: it stays there and does not wander round it.
    away: Vec3,
    tear: Option<Tear>,
    /// Where its teeth are and how far its head tips, when it is told.
    teeth: Option<(Vec3, f32)>,
    /// Where the teeth were last, and how far they still are from there.
    last: Vec3,
    lag: [Vec3; 2],
    /// The bends of the neck it is on its way to, and how far it is from them.
    neck: Option<([f32; 4], [[f32; 2]; 4])>,
    /// The trunk it must not lie in.
    trunk: Option<Trunk>,
    /// How fast its hind feet went as it took hold.
    hind: [Vec3; 2],
    /// Speed of the body, and of its height, tilt and turn.
    speed: [Vec3; 2],
    /// Where its forefeet are from where they should be, and how fast that shrinks.
    off: [[Vec3; 2]; 2],
}

impl Grip {
    /// How it moves its teeth in what it eats, up and down, and how hard it pulls just now.
    fn gnaws(&self, quick: f32) -> (f32, f32) {
        if !self.eats {
            return (0.0, 0.0);
        }
        let beat = (self.since * 0.23 * quick).fract();
        let pull = ease((beat / 0.10).min(1.0)) * (1.0 - ease(((beat - 0.16) / 0.10).clamp(0.0, 1.0)));
        ((TAU * CHEWS * quick * self.since).sin() * (1.0 - pull), pull)
    }
}

/// How it tears a piece off: it hauls until the piece gives, and chews that.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tear {
    way: Vec3,
    hauls: bool,
    /// Since it began to haul or to chew.
    time: f32,
    /// How many pieces it has had.
    had: u32,
    /// Where its teeth are from where it bit, and their speed.
    off: [Vec3; 2],
}

impl Tear {
    /// How hard it pulls: not at once, and in surges.
    fn hard(&self, quick: f32) -> f32 {
        if !self.hauls {
            return 0.0;
        }
        let t = self.time * quick;
        ease(((t - 0.45) / 0.5).clamp(0.0, 1.0)) * (0.78 + 0.22 * (t * 6.0).sin())
    }

    fn step(&mut self, dt: f32, h: f32, quick: f32) {
        self.time += dt;
        let t = self.time * quick;
        if self.hauls && t > 3.4 {
            // Nobody said that it gave.
            (self.hauls, self.time) = (false, 0.0);
        } else if !self.hauls && t > 2.6 {
            (self.hauls, self.time) = (true, 0.0);
            self.had += 1;
        }
        let t = self.time * quick;
        let aside = Vec3::Y.cross(self.way).normalize_or(Vec3::X);
        let (goal, w) = if self.hauls {
            let shakes = ease(((t - 1.0) / 0.5).clamp(0.0, 1.0)) * (TAU * 2.4 * t).sin();
            (self.way * 0.40 * self.hard(quick) + aside * SHAKES * shakes, 16.0)
        } else {
            // What it pulled at is loose all at once, and its head flies back.
            let flies = 0.12 * (-3.0 * t).exp();
            (self.way * (0.36 + flies) + Vec3::Y * 0.012 * (TAU * CHEWS * t).sin(), 20.0)
        };
        let w = w * quick;
        self.off[1] += ((goal * h - self.off[0]) * w * w - self.off[1] * 2.0 * w) * dt;
        self.off[0] += self.off[1] * dt;
    }
}

/// How an animal pulls at what is between its teeth: see [`Walker::pulls`].
#[derive(Clone, Copy, Debug)]
pub struct Pull {
    /// Where that is now.
    pub at: Vec3,
    /// 0 to 1.
    pub hard: f32,
}

/// Prey between the teeth of one that walks off with it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Load {
    /// On its left, 1, or on its right, and how far: a big one needs room beside its legs.
    side: f32,
    wide: f32,
    pub told: f32,
    /// How high it carries it, in leg lengths.
    high: f32,
    /// Turns this way round, 1 or -1, whichever is nearer, until it is there.
    round: f32,
    /// Where its teeth are from its body, and their speed.
    off: [Vec3; 2],
    neck: Option<([f32; 4], [[f32; 2]; 4])>,
}

/// An animal that was hit.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fall {
    /// How fast the hit moves it along the ground.
    push: Vec3,
    /// Down on this side: 1 its left.
    side: f32,
    /// The same, but it goes over from one side to the other in a moment, not at once.
    pull: f32,
    pub falls: bool,
    /// How far over it is, in radians, and how fast it goes.
    pub over: [f32; 2],
    time: f32,
    pub fights: f32,
    free: [(Vec3, Vec3); 4],
    /// Somebody hangs on it: how long it still keeps its feet, if they do not hold it.
    held: bool,
    keeps: Option<f32>,
    /// Since it was first hit, and since it was told how hard it fights.
    since: f32,
    told: f32,
    /// How wildly it throws itself about just now.
    pub fury: f32,
    /// Dragged along: how far its neck is lifted, since when nobody has said so, where it
    /// was, and how fast it goes.
    hang: f32,
    towed: f32,
    last: Vec3,
    tow: Vec3,
    /// How high it hangs off the ground, in its own leg lengths.
    raise: f32,
    /// How fast it swings aside, out of the way of the legs of the one that drags it.
    swings: f32,
    /// How far it still is from the teeth that took hold of it.
    slip: Vec3,
}

/// What an animal does to tear itself loose, on top of how it stands, goes or lies.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Writhes {
    /// The bends of its neck and the turn to the side, as in `Walker::neck`.
    pub neck: [f32; 4],
    /// What each of the three turns aside besides: the neck kinks, and the head beats back
    /// at the face of the one that bites.
    pub kink: [f32; 3],
    /// Neck and nape twist along their length.
    pub twist: f32,
    /// The head rolls about its nose.
    pub roll: f32,
    /// Its trunk: nose down, over to its left, bent to its left, back rounded.
    pub pitch: f32,
    pub lean: f32,
    pub curl: f32,
    pub arch: f32,
    pub fury: f32,
}

/// Lying flat on its side.
const FLAT: f32 = 1.48;

/// How long an animal of a deer's height stays up with a cat on its back that is
/// heavy enough to bring it down, in seconds. A guess: nobody seems to have timed it.
const KEEPS: f32 = 1.1;

/// How far a cat's jaws are open as it strikes, and while it holds a neck between
/// them, in radians. Both are guesses: no measured gape of a hunting cat was found.
pub(crate) const WIDE: f32 = 1.0;
const SHUT: f32 = 0.42;

/// How far it shakes its head to each side as it tears, in leg lengths. A guess.
const SHAKES: f32 = 0.09;

/// How often a cat of a puma's size chews in a second. A guess between 0.6 and 5.6, what
/// Virot and others (2017) give as the bounds for any mammal of 60 kg.
const CHEWS: f32 = 2.1;

/// How fast an animal walks with prey as heavy as itself between its teeth, in leg
/// lengths a second. A guess.
const TOWS: f32 = 1.3;

/// It fights in bouts and gets its breath between them: 0 to 1.
fn bout(t: f32) -> f32 {
    ((t * 0.9).sin() + 0.6 * (t * 2.3 + 1.0).sin() + 0.5).clamp(0.0, 1.0)
}

/// A distance that dies away like something with weight.
fn fades([x, v]: &mut [Vec3; 2], w: f32, dt: f32) {
    settles(x, v, Vec3::ZERO, w, dt);
}

/// A bone turned like this, but no more than so far below its start: `high` is how
/// far above it the end must come at least. One that `trails` is laid out behind.
pub(super) fn lifted(turn: Quat, bone: Vec3, high: f32, yaw: f32, trails: f32) -> Quat {
    let tip = turn * bone;
    if tip.y >= high {
        return turn;
    }
    let long = bone.length();
    let high = high.clamp(-0.98 * long, 0.98 * long);
    let ahead = Quat::from_rotation_y(yaw) * Vec3::NEG_Z;
    let much = trails * ((high - tip.y) / (0.3 * long)).min(1.0);
    let flat = (tip.with_y(0.0) + ahead * 0.6 * long * much).try_normalize().unwrap_or(ahead) * (long * long - high * high).sqrt();
    Quat::from_rotation_arc(tip / long, (flat + Vec3::Y * high) / long) * turn
}

impl Walker {
    /// Where the skin is at `part`, on its left with `side` above 0, else on its right.
    pub fn on(&self, part: Part, side: f32) -> Vec3 {
        let (k, p) = self.contacts.get().spots[part as usize][usize::from(side < 0.0)];
        let (turn, at) = self.pose().joints[k];
        at + turn * p
    }

    /// Where a cat of that hip height, on its left with `side` above 0, puts its forepaws and
    /// its teeth on it: for [`Walker::hold`], every step. The nape of a small one, which
    /// is pinned along its whole length; the throat of a big one once it is down. The
    /// side of the throat is measured, the paws are a guess.
    pub fn held_at(&self, side: f32, hip: f32) -> ([Vec3; 2], Vec3) {
        let up = self.upper().filter(|_| self.fallen() > 0.6);
        let at = |part: [Part; 3], side: f32| {
            let [a, b, bite] = part.map(|p| self.on(p, side));
            ([a, b], bite)
        };
        // Round one that is much taller no arm reaches, and its nape is too high.
        let tall = self.plan.hip > 1.6 * hip;
        match up {
            up if self.plan.hip < 0.5 * hip => at([Part::Shoulder, Part::Flank, Part::Nape], up.unwrap_or(side)),
            Some(up) => at([Part::Neck, Part::Shoulder, Part::Throat], up),
            None if tall => at([Part::Shoulder, Part::Withers, Part::Neck], side),
            None => {
                let (paws, bite) = at([Part::Shoulder, Part::Withers, Part::Nape], side);
                ([paws[0], self.on(Part::Withers, -side)], bite)
            }
        }
    }

    /// Leap at somebody: like [`Walker::leap`], so that these two places are in
    /// reach of its forepaws as it comes down. Then [`Walker::hold`] them.
    pub fn leap_on(&mut self, paws: [Vec3; 2]) -> bool {
        self.leap(self.under(paws))
    }

    /// As [`Walker::lands_in`], for [`Walker::leap_on`].
    pub fn reaches_in(&self, paws: [Vec3; 2]) -> Option<f32> {
        self.lands_in(self.under(paws))
    }

    /// Where its forefeet would land to have those in reach.
    fn under(&self, paws: [Vec3; 2]) -> Vec3 {
        let h = self.plan.hip;
        let mid = 0.5 * (paws[0] + paws[1]);
        let way = (mid - self.at).with_y(0.0).normalize_or_zero();
        let up = (mid.y - self.at.y - 0.95 * h).max(0.0);
        (mid - way * 0.40 * h).with_y(self.at.y + up)
    }

    /// Hold on with the forepaws, left and right, and with the teeth. Tell it
    /// every step where those places are now, from the leap on; it lets go when it is not told
    /// any more. Its hind feet stay on the ground and go along.
    pub fn hold(&mut self, paws: [Vec3; 2], bite: Vec3) {
        self.takes(paws, bite, false);
        if let Some(g) = &mut self.grip {
            g.tear = None;
        }
    }

    /// Eat there, its forepaws on it left and right of its mouth.
    pub fn feeds(&mut self, at: Vec3) {
        let h = self.plan.hip;
        let ground = self.at.y;
        let away = self.eats_from(at);
        let aside = Vec3::Y.cross(away);
        // Its paws lie before it, not in what it eats.
        let paws = [1.0, -1.0].map(|s| (at - away * 0.16 * h + aside * s * 0.20 * h).with_y(ground + 0.5 * (at.y - ground)));
        let paws = self.paws_on(paws);
        self.takes(paws, at, true);
        if let Some(g) = &mut self.grip {
            g.tear = None;
        }
    }

    /// Which way it faces what it eats at `at`.
    fn eats_from(&self, at: Vec3) -> Vec3 {
        self.grip.filter(|g| g.eats).map_or_else(|| (at - self.at).with_y(0.0).normalize_or(Vec3::Z), |g| g.away)
    }

    /// Forepaws that press against the body it eats from, and not into it.
    fn paws_on(&self, paws: [Vec3; 2]) -> [Vec3; 2] {
        let Some((t, _)) = &self.near else { return paws };
        paws.map(|at| {
            let paw = Ball { at, wide: 0.05 * self.plan.hip, of: Of::Shank };
            at + solid::clears(std::iter::once(paw), &t.solid(true), t.ends[1] - t.ends[0])
        })
    }

    /// Eat there, but with its teeth at `teeth` and its head tipped aside by `tips`
    /// radians, for one whose every bite is told: to snip and haul at skin that pulls back.
    /// Its jaws do as [`Walker::opens`] says.
    pub fn feeds_so(&mut self, at: Vec3, teeth: Vec3, tips: f32) {
        self.feeds(at);
        if let Some(g) = &mut self.grip {
            g.teeth = Some((teeth, tips));
        }
    }

    /// Tear at it there, up and back along `way`: it takes hold, hauls and shakes its head
    /// until the piece [`Walker::gives`], and chews that before it takes hold again. Tell it
    /// every step, as with [`Walker::feeds`].
    pub fn tears(&mut self, at: Vec3, way: Vec3) {
        let h = self.plan.hip;
        let away = self.eats_from(at);
        let aside = Vec3::Y.cross(away);
        // It holds the rest down with its paws, on both sides of where it opens it.
        let paws = [1.0, -1.0].map(|s| (at - away * 0.10 * h + aside * s * 0.33 * h).with_y(self.at.y + 0.8 * (at.y - self.at.y)));
        let paws = self.paws_on(paws);
        self.takes(paws, at, true);
        let way = way.normalize_or(Vec3::Y);
        if let Some(g) = &mut self.grip {
            g.tear.get_or_insert(Tear { way, hauls: true, time: 0.0, had: 0, off: [Vec3::ZERO; 2] }).way = way;
        }
    }

    /// Where the skin or meat between its teeth is now and how hard it pulls at it, while
    /// it [`tears`](Walker::tears).
    pub fn pulls(&self) -> Option<Pull> {
        let quick = (0.75 / self.plan.hip).max(1.0).sqrt();
        let hard = self.grip?.tear?.hard(quick);
        (hard > 0.0).then(|| Pull { at: self.bite_at(), hard })
    }

    /// What it pulls at has come off.
    pub fn gives(&mut self) {
        if let Some(t) = self.grip.as_mut().and_then(|g| g.tear.as_mut()).filter(|t| t.hauls) {
            (t.hauls, t.time) = (false, 0.0);
        }
    }

    /// Walk off with prey that is down, held at `at` between its teeth. Tell it every step.
    /// It goes where its [`Intent`] says, no faster than it can with such a load, and the
    /// prey comes along beside it by [`Walker::dragged`].
    pub fn drags(&mut self, at: Vec3) {
        let mouth = self.bite_at();
        if let Some(l) = &mut self.load {
            // No higher than the neck of the prey can be lifted.
            let (off, dt) = ((at.y - mouth.y) / self.plan.hip, l.told);
            l.high = (l.high + (25.0 * off.clamp(-0.05, 0.05) + 0.3 * (0.40 - l.high)) * dt).clamp(0.10, 0.40);
            l.told = 0.0;
            return;
        }
        let own = |p: Vec3| Quat::from_rotation_y(-self.yaw) * (p - self.at);
        // Its legs point away from the one that drags it.
        let trunk = self.grip.and_then(|g| g.trunk);
        let out = trunk.filter(|t| t.back.length() > 0.3).map_or(own(at), |t| own(self.at - t.back));
        let side = if out.x < 0.0 { -1.0 } else { 1.0 };
        let wide = if self.near.is_some_and(|(t, _)| t.mass > 0.35 * self.plan.mass) { 0.52 } else { 0.42 };
        self.load = Some(Load { side, wide, round: 0.0, told: 0.0, high: 0.40, off: [own(self.bite_at()), Vec3::ZERO], neck: None });
        self.lets_go();
    }

    /// Dead or as good as dead, it is dragged by the place `held` on it, which the other
    /// has at `to` now: `b.dragged(b.on(part, side), a.bite_at(), a.trunk_of())`, every
    /// step. Its body slides after, beside the legs `of` the other, and its neck is lifted
    /// as far as that.
    pub fn dragged(&mut self, held: Vec3, to: Vec3, of: Trunk) {
        let h = self.plan.hip;
        let small = self.plan.mass < 0.35 * of.mass;
        let Some(f) = self.fall.as_mut().filter(|f| f.falls) else { return };
        if f.towed > 0.1 {
            f.slip = held - to;
        }
        let dt = f.towed.min(0.02);
        f.towed = 0.0;
        let to = to + f.slip;
        let off = (to.y - held.y) / h;
        f.hang = (f.hang + (100.0 * off).clamp(-3.0, 3.0) * dt).clamp(0.0, 0.9);
        // A small one is lifted off the ground, and hangs.
        if small && (off < 0.0 || f.hang > 0.85) {
            f.raise = (f.raise + (12.0 * off).clamp(-2.0, 2.0) * dt).max(0.0);
        }
        let arm = (held - self.at).with_y(0.0);
        let long = arm.length().max(0.1 * h);
        let d = (to - held).with_y(0.0);
        // The ground holds its body back, so that it turns to where it is pulled.
        let turn = d.dot(vec3(arm.z, 0.0, -arm.x)) / long / (long + 0.35 * h);
        // Those legs push it aside.
        let swings = f.swings;
        let own = self.trunk_of();
        let line = of.ends[1] - of.ends[0];
        let along = line.with_y(0.0).normalize_or(Vec3::Z);
        let away = Vec3::Y.cross(along) * -own.back.dot(Vec3::Y.cross(along)).signum();
        let mut push = 0.0f32;
        for p in own.ends {
            let part = (p - of.ends[0]).dot(along);
            let past = (part - line.length() - 0.2 * h).max(-0.2 * h - part).max(0.0) / (0.3 * h);
            let deep = (of.thick + own.thick - (p - of.ends[0]).dot(away)) * (1.0 - past).max(0.0);
            let lever = (p - held).with_y(0.0);
            let by = away.dot(vec3(lever.z, 0.0, -lever.x)) / lever.length_squared().max(0.01);
            let by = deep.max(0.0) * by.clamp(-3.0, 3.0);
            if by.abs() > push.abs() { push = by }
        }
        // And its trunk keeps out of each of the legs that walk beside it, but it trails
        // behind and is not pushed along ahead.
        let trails = (own.ends[0] - held).with_y(0.0).normalize_or(-along);
        let out = trails.dot(-along).clamp(-1.0, 1.0).acos();
        let opens = Vec3::Y.cross(trails).dot(-along).signum() * -1.0;
        for a in own.bulk.iter().filter(|a| a.of == Of::Trunk) {
            for l in of.bulk.iter().filter(|l| matches!(l.of, Of::Limb | Of::Shank)) {
                let d = a.at - l.at;
                let need = a.wide + 1.8 * l.wide;
                if d.length_squared() >= need * need {
                    continue;
                }
                let way = d.with_y(0.0).normalize_or(away);
                let deep = (need * need - d.y * d.y).max(0.0).sqrt() - d.with_y(0.0).length();
                let lever = (a.at - held).with_y(0.0);
                let by = deep * (way.dot(vec3(lever.z, 0.0, -lever.x)) / lever.length_squared().max(0.03)).clamp(-3.0, 3.0);
                let by = if by * opens > 0.0 { by * (1.0 - (out - 0.85) / 0.25).clamp(0.0, 1.0) } else { by };
                if by.abs() > push.abs() { push = by }
            }
        }
        let quick = (0.85 / h).max(1.0).sqrt();
        let swings = swings + ((24.0 * push).clamp(-2.0, 2.0) - swings) * (14.0 * quick * dt).min(1.0);
        if let Some(f) = &mut self.fall {
            f.swings = swings;
        }
        let turn = turn + swings * dt;
        self.yaw += turn;
        let at = to - Quat::from_rotation_y(turn) * arm;
        self.at = vec3(at.x, self.at.y, at.z);
    }

    /// The neck of one that carries.
    pub(super) fn tows(&mut self, dt: f32) {
        let Some(mut l) = self.load else { return };
        let h = self.plan.hip;
        l.told += dt;
        // Low and to the side, so that it does not walk on what it drags.
        let goal = vec3(l.wide * l.side, l.high, 1.07 - 0.36 * l.wide) * h;
        let w = 4.0 * (0.75 / h).max(1.0).sqrt();
        l.off[1] += ((goal - l.off[0]) * w * w - l.off[1] * 2.0 * w) * dt;
        l.off[0] += l.off[1] * dt;
        let to = self.at + Quat::from_rotation_y(self.yaw) * l.off[0];
        l.neck = self.bites(dt, to, -0.25 * l.side, l.neck);
        self.load = (l.told < 0.1).then_some(l);
    }

    /// How it goes with something heavy between its teeth.
    pub(super) fn bears_load(&mut self, want: &mut Intent) {
        if self.load.is_none() {
            return;
        }
        let h = self.plan.hip;
        // It heaves with every step.
        let heaves = 0.88 + 0.12 * (2.0 * TAU * self.phase).sin();
        want.speed = want.speed.min(TOWS * h * heaves);
        want.turn = want.turn.clamp(-0.6, 0.6);
        want.low = want.low.max(0.35);
        want.head = Head::Easy;
        // Where its hind end would swing into the other one it goes straight on until that one
        // trails after it, and where it stands it turns the other way round.
        if let Some((t, _)) = self.near {
            let own = self.bulk_in(&self.pose().joints);
            let deep = |turn: f32| {
                let turn = Quat::from_rotation_y(turn);
                let own = own.iter().filter(|b| b.of != Of::None && b.of != Of::Neck).map(|b| Ball { at: self.at + turn * (b.at - self.at), ..*b });
                solid::beside(own, &t.solid(self.load.is_none()), t.ends[1] - t.ends[0], Vec3::ZERO).length()
            };
            let now = deep(0.0);
            let [on, back] = [1.0, -1.0].map(|s| deep(s * 0.35 * want.turn.signum()));
            if let Some(l) = &mut self.load {
                let walks = want.speed > 0.2 * h;
                if l.round * want.turn >= 0.0 || want.turn.abs() < 0.05 || walks {
                    l.round = 0.0;
                }
                if l.round == 0.0 && want.turn.abs() > 0.05 && on > now + 0.03 * h && back < on {
                    if walks {
                        want.turn = 0.0;
                    } else {
                        l.round = -want.turn.signum();
                    }
                }
                if l.round != 0.0 {
                    want.turn = 0.6 * l.round;
                }
            }
        }
    }

    /// One that walks beside another one's body does not walk into it.
    pub(super) fn goes_beside(&mut self, dt: f32) {
        let Some((t, _)) = self.near.filter(|_| self.leap.is_none()) else { return };
        let h = self.plan.hip;
        let own = self.bulk_in(&self.pose().joints);
        let own = own.iter().filter(|b| b.of != Of::None && b.of != Of::Neck).copied();
        let off = solid::beside(own, &t.solid(self.load.is_none()), t.ends[1] - t.ends[0], Vec3::ZERO);
        self.at += (off * (10.0 * dt).min(1.0)).clamp_length_max(1.5 * h * dt);
    }

    /// No leg from the one at `first` on goes through the other one's body: a foot on the
    /// ground is shoved aside, one in the air goes over it.
    pub(super) fn feet_beside(&mut self, dt: f32, first: usize, ground: &impl Fn(Vec2) -> f32) {
        let near = self.near.filter(|_| self.leap.is_none());
        if near.is_none() && self.feet.iter().all(|f| f.aside == [Vec3::ZERO; 2]) {
            return;
        }
        let h = self.plan.hip;
        let quick = (0.85 / h).max(1.0).sqrt();
        let joints = near.map(|_| self.pose().joints);
        let free = self.load.is_none();
        for (i, f) in self.feet.iter_mut().enumerate().skip(first) {
            let need = near.zip(joints.as_ref()).map_or(Vec3::ZERO, |((t, _), joints)| {
                let toe = f.toe + f.late.off[0];
                let root = joints[self.plan.legs[i].lower].1;
                let own = [0.04, 0.25, 0.5, 0.75].into_iter().map(|k| Ball { at: toe.lerp(root, k), wide: 0.06 * h, of: Of::Shank });
                let line = t.ends[1] - t.ends[0];
                let off = if !free {
                    solid::beside_near(own, &t.solid(free), line, t.ends[0], joints[self.plan.legs[i].upper].1)
                } else if f.air.is_some() { solid::clears(own, &t.solid(free), t.ends[1] - t.ends[0]) } else { solid::beside(own, &t.solid(free), t.ends[1] - t.ends[0], f.aside[0]) };
                // No further than the leg goes.
                let leg = &self.plan.legs[i];
                let long: f32 = [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&j| self.plan.bones[j].head.distance(self.plan.bones[j].tail)).sum();
                let root = joints[leg.upper].1;
                let to = root + (toe + off.clamp_length_max(0.6 * h) - root).clamp_length_max(0.96 * long);
                let off = to - toe;
                off.with_y(off.y + (ground(vec2(to.x, to.z)) - to.y).max(0.0))
            });
            let [x, v] = &mut f.aside;
            // With a load it steps over to its own side, no faster than it steps else.
            settles(x, v, need, if free { 36.0 } else { 24.0 } * quick, dt);
            if near.is_none() && x.length() < 1e-4 {
                f.aside = [Vec3::ZERO; 2];
            }
        }
    }

    /// Where a foot comes down beside the other one's body, when it would be in it.
    pub(super) fn foot_beside(&self, to: Vec3, ground: &impl Fn(Vec2) -> f32) -> Vec3 {
        let Some((t, _)) = self.near else { return to };
        let (free, line) = (self.load.is_none(), t.ends[1] - t.ends[0]);
        let own = shank(to, self.plan.hip);
        let off = if free { solid::beside(own, &t.solid(true), line, Vec3::ZERO) } else { solid::beside_near(own, &t.solid(false), line, t.ends[0], self.at) };
        let to = to + off.clamp_length_max(0.5 * self.plan.hip);
        to.with_y(ground(vec2(to.x, to.z)))
    }

    fn takes(&mut self, paws: [Vec3; 2], bite: Vec3, eats: bool) {
        if let Some(g) = &mut self.grip {
            if g.told > 0.0 {
                let new = 0.5 * (paws[0] + paws[1] - g.paws[0] - g.paws[1]) / g.told;
                // Another hold is not a movement.
                let new = if new.length() < 12.0 { new } else { Vec3::ZERO };
                g.drift += (new - g.drift) * (g.told * 30.0).min(1.0);
                // The paws let go of the one place and reach for the other.
                for i in 0..2 {
                    let jump = paws[i] - g.paws[i] - g.drift * g.told;
                    if jump.length() > 0.05 * self.plan.hip {
                        g.off[i][0] -= jump;
                    }
                }
            }
            if eats && !g.eats {
                g.away = (bite - self.at).with_y(0.0).normalize_or(Vec3::Z);
            }
            (g.paws, g.bite, g.told, g.eats, g.teeth) = (paws, bite, 0.0, eats, None);
        } else {
            self.grip = Some(Grip { paws, bite, drift: Vec3::ZERO, told: 0.0, since: 0.0, eats, away: (bite - self.at).with_y(0.0).normalize_or(Vec3::Z), tear: None, teeth: None, last: bite, lag: [Vec3::ZERO; 2], neck: None, hind: [Vec3::ZERO; 2], ahead: Vec3::ZERO, trunk: None, speed: [Vec3::ZERO; 2], off: [[Vec3::ZERO; 2]; 2] });
        }
    }

    /// The body of the one it holds, drags or walks round, see [`Walker::trunk_of`]: its own
    /// body stays beside it. Tell it every step.
    pub fn beside(&mut self, trunk: Trunk) {
        if let Some(g) = &mut self.grip {
            g.trunk = Some(trunk);
        }
        self.near = Some((trunk, 0.0));
    }

    /// Its trunk, for one that holds it.
    pub fn trunk_of(&self) -> Trunk {
        let pose = self.pose();
        let ends = [bone::PELVIS, bone::NECK].map(|k| pose.joints[k].1);
        let back = (pose.joints[bone::LOIN].0 * Vec3::Y).with_y(0.0);
        let [side, top] = [Part::Flank, Part::Withers].map(|p| self.contacts.get().spots[p as usize][0].1);
        let down = back.length().min(1.0);
        Trunk { ends, thick: side.x.abs() + (top.y.abs().max(side.x.abs()) - side.x.abs()) * down, back, mass: self.plan.mass, bulk: self.bulk_in(&pose.joints) }
    }

    /// Where its mouth is.
    pub fn bite_at(&self) -> Vec3 {
        self.mouth(self.neck.map(|n| n.0))
    }

    /// Opens its jaws this far, in radians, for as long as it is told so every step: to
    /// roar or to yawn. It bites and chews without that. Only one with
    /// [`crate::Plan::with_jaws`] shows it.
    pub fn opens(&mut self, gape: f32) {
        self.gape[2] = gape.max(1e-3);
    }

    /// Draws its lips so, till it is told otherwise. Only a wolf
    /// [with jaws](crate::Plan::with_jaws) shows it.
    pub fn grins(&mut self, so: Grin) {
        self.grin = so;
    }

    /// How far its jaws are open, in radians.
    pub fn gape(&self) -> f32 {
        self.gape[0]
    }

    /// The jaws open on the way to the prey and close on it; at a meal they chew.
    pub(super) fn gapes(&mut self, dt: f32) {
        let quick = (0.75 / self.plan.hip).max(1.0).sqrt();
        let told = self.gape[2];
        let (want, rate) = if told > 0.0 {
            (told, 12.0)
        } else if self.leap.is_some() {
            // Wide open just before it hits, not all the way through the air.
            (if self.grip.is_some() { WIDE * ease(((self.leaping().unwrap_or(0.0) - 0.45) / 0.35).clamp(0.0, 1.0)) } else { 0.0 }, 22.0)
        } else if let Some(g) = &self.grip {
            if let Some(t) = g.tear {
                let s = t.time * quick;
                if !t.hauls {
                    // Before it chews it has to get it into its mouth.
                    (0.07 + 0.15 * (1.0 - (TAU * CHEWS * s).cos()), 30.0 * quick)
                } else {
                    (if s < 0.32 { 0.62 } else { 0.10 }, 26.0 * quick)
                }
            } else if g.eats {
                let (gnaws, pulls) = g.gnaws(quick);
                (0.06 + 0.17 * (1.0 + gnaws) * (1.0 - pulls), 30.0 * quick)
            } else {
                // It strikes with its jaws open and shuts them on what is between them.
                (if g.since < 0.05 { WIDE } else { SHUT }, 24.0 * quick)
            }
        } else if self.load.is_some() {
            (0.8 * SHUT, 20.0 * quick)
        } else {
            (self.face.as_ref().map_or(0.0, |f| f.gape()), if self.face.is_some() { 24.0 } else { 9.0 })
        };
        let [x, v, _] = &mut self.gape;
        settles(x, v, want, rate, dt);
        *x = x.max(0.0);
    }

    /// Whether it has hold of something.
    pub fn holds(&self) -> bool {
        self.grip.is_some_and(|g| g.since > 0.0)
    }

    /// Hit from `from` so that its body is pushed at `how_hard` metres a second: what
    /// hit it, by its weight, shared by both (`m1 * v / (m1 + m2)`). It catches itself
    /// with a step or two, or goes down on its side. True when it falls.
    pub fn struck(&mut self, from: Vec3, how_hard: f32) -> bool {
        self.hit(from, how_hard, false)
    }

    /// The same by one that holds on: what hangs on it pulls it over to its own side, so
    /// that it lies with its back to it. It takes less to bring it down.
    pub fn grabbed(&mut self, by: Vec3, how_hard: f32) -> bool {
        self.hit(by, how_hard, true)
    }

    /// Where the one is that hangs on it, told every step: a leap can carry a hunter over its
    /// back, and it goes down to the side where the weight is.
    pub fn held_from(&mut self, from: Vec3) {
        let own = Quat::from_rotation_y(-self.yaw) * (from - self.at);
        let h = self.plan.hip;
        if let Some(f) = self.fall.as_mut().filter(|f| f.held && !f.falls && f.keeps.is_none_or(|k| k > 0.25)) {
            if own.x * f.side < -0.12 * h {
                f.side = -f.side;
            }
        }
    }

    fn hit(&mut self, from: Vec3, how_hard: f32, hangs: bool) -> bool {
        let h = self.plan.hip;
        let push = (self.at - from).with_y(0.0).normalize_or(Vec3::X) * how_hard;
        let mut fall = self.fall.unwrap_or(Fall { push: Vec3::ZERO, side: 1.0, pull: 0.0, falls: false, over: [0.0; 2], time: 0.0, fights: 1.0, free: [(Vec3::ZERO, Vec3::ZERO); 4], held: false, keeps: None, since: 0.0, told: 0.0, fury: 0.0, hang: 0.0, towed: 9.0, last: self.at, tow: Vec3::ZERO, slip: Vec3::ZERO, raise: 0.0, swings: 0.0 });
        fall.push += push;
        if !fall.falls {
            let own = Quat::from_rotation_y(-self.yaw) * fall.push;
            fall.side = if own.x < 0.0 { -1.0 } else { 1.0 };
            // It can put its feet half its height aside, and further along.
            let far = vec2(own.x, 0.5 * own.z).length() * (h / G).sqrt();
            let falls = far > if hangs { 0.38 } else { 0.5 } * h;
            if hangs {
                let own = Quat::from_rotation_y(-self.yaw) * (from - self.at);
                fall.side = if own.x < 0.0 { -1.0 } else { 1.0 };
                fall.held = true;
                fall.told = 0.0;
                if falls && fall.keeps.is_none() {
                    // A small one has no legs to hold out with.
                    fall.keeps = Some(KEEPS * (h / 0.85).min(1.2).powi(2));
                }
            }
            // Weight on its back bends its legs.
            self.dip.1 -= 0.35 * how_hard;
            if falls && !hangs {
                self.topples(&mut fall, (own.x.abs() / (0.85 * h)).max(0.8));
            }
        }
        if fall.pull == 0.0 {
            fall.pull = fall.side;
        }
        self.fall = Some(fall);
        fall.falls || fall.keeps.is_some()
    }

    /// Its feet no longer hold it.
    fn topples(&mut self, fall: &mut Fall, rate: f32) {
        self.leap = None;
        fall.falls = true;
        fall.keeps = None;
        fall.time = 0.0;
        fall.over[1] = fall.over[1].max(rate);
        let was = self.at + Vec3::Y * self.dip.0;
        for (free, f) in fall.free.iter_mut().zip(&mut self.feet) {
            (f.toe, f.aside) = (f.shown(), [Vec3::ZERO; 2]);
            f.late = Late::default();
            *free = (f.toe - was, f.seen.1 - vec3(self.yaw.sin(), 0.0, self.yaw.cos()) * self.speed);
        }
        fall.push += vec3(self.yaw.sin(), 0.0, self.yaw.cos()) * self.speed;
        self.speed = 0.0;
    }

    /// How far over it is on its way down: 0 on its feet, 1 on its side.
    fn down_by(&self) -> f32 {
        self.fall.filter(|f| f.falls).map_or(0.0, |f| ease((f.over[0] / FLAT).clamp(0.0, 1.0)))
    }

    /// How it twists to get loose. Its neck pulls away from the side the teeth are on,
    /// whips back and tears away again, and the trunk bucks and wrings under the claws.
    /// On its feet and on the ground, each by itself. None of it is measured.
    fn both(&self) -> [Writhes; 2] {
        let Some(f) = self.fall.filter(|f| f.fury > 0.0 || f.hang > 0.0) else { return [Writhes::default(); 2] };
        let quick = (0.85 / self.plan.hip).max(1.0).sqrt();
        let t = f.since * quick;
        let away = -f.pull;
        let (one, two) = ((5.6 * t).sin(), (8.7 * t + 0.7).sin());
        let slow = (2.3 * t + 0.6).sin();
        let k = f.fury;
        // It yanks: quick one way, slower back.
        let yank = |x: f32| (x + 0.55 * x.sin()).sin();
        let (beats, whips) = (yank(6.6 * t - 0.4), yank(5.0 * t + 0.9));
        // Its body gives way to the weight, and its head tears away all the more.
        let more = if f.falls || f.keeps.is_some() { 0.14 } else { 0.0 };
        let up = Writhes {
            neck: [-0.16 + 0.34 * beats, 0.12 + 0.34 * one, 0.10 - 0.46 * beats, away * (0.60 + 0.62 * one + 0.25 * two)].map(|x| x * k),
            kink: [0.22 + more + 0.22 * beats, -0.10 + more - 0.42 * beats, -0.25 + more - 0.50 * beats].map(|x| away * x * k),
            twist: away * 0.40 * whips * k,
            roll: away * (0.10 + 0.52 * (5.6 * t + 1.1).sin()) * k,
            pitch: 0.16 * (6.4 * t + 2.6).sin() * k,
            lean: -away * (0.05 + 0.13 * slow + 0.05 * one) * k,
            curl: away * (0.12 + 0.50 * whips) * k,
            arch: 0.21 * yank(6.4 * t) * k,
            fury: k,
        };
        // On the ground the neck arches back and whips forward and the trunk heaves.
        let (three, four) = ((7.4 * t).sin(), (4.3 * t + 0.9).sin());
        // A small one is pressed to the ground.
        let free = (self.plan.hip / 0.6).clamp(0.35, 1.0) * k;
        let lies = Writhes {
            neck: [0.55 * three - 0.24, 0.45 * four, 0.32 * two - 0.42 * three, 0.0].map(|x| x * k),
            kink: [0.10 + 0.25 * beats, -0.10 - 0.42 * beats, -0.15 - 0.50 * beats].map(|x| away * x * k),
            twist: away * 0.45 * whips * k,
            roll: 0.55 * (7.4 * t + 1.2).sin() * k,
            pitch: 0.0,
            lean: -away * (0.16 + 0.12 * slow + 0.08 * one) * free,
            curl: 0.42 * whips * free,
            arch: 0.24 * yank(5.6 * t) * free,
            fury: k,
        };
        // Lifted by its neck, its head hangs down from there.
        let mut lies = lies;
        lies.kink[0] += away * f.hang;
        lies.kink[2] -= away * 0.6 * f.hang;
        [up, lies]
    }

    pub(super) fn writhes(&self) -> Writhes {
        let ([a, b], part) = (self.both(), self.down_by());
        let mix = |a: f32, b: f32| a + (b - a) * part;
        Writhes {
            neck: std::array::from_fn(|i| mix(a.neck[i], b.neck[i])),
            kink: std::array::from_fn(|i| mix(a.kink[i], b.kink[i])),
            twist: mix(a.twist, b.twist),
            roll: mix(a.roll, b.roll),
            pitch: mix(a.pitch, b.pitch),
            lean: mix(a.lean, b.lean),
            curl: mix(a.curl, b.curl),
            arch: mix(a.arch, b.arch),
            fury: a.fury,
        }
    }

    /// Where it wants to go with a cat on its back: off, and round to the side where the weight
    /// hangs, so that its rump swings away from the one that hangs there.
    pub(super) fn bolts(&self, want: &mut Intent) {
        let Some(f) = self.fall.filter(|f| f.held && !f.falls && f.fury > 0.05) else { return };
        let h = self.plan.hip;
        let quick = (0.85 / h).max(1.0).sqrt();
        let whirl = (1.7 * f.since * quick + 0.5).sin();
        want.speed = want.speed.max(0.85 * (G * h).sqrt() * f.fury);
        // One that is pulled over gives way to the weight, another tears away from it.
        let gives = if f.keeps.is_some() { 1.0 } else { -1.0 };
        want.turn += gives * f.pull * 2.0 * quick * whirl * f.fury;
        want.alarm = want.alarm.max(f.fury);
        want.head = Head::Up;
    }

    /// The side that is up when it is down on the other: 1 its left, -1 its right.
    pub fn upper(&self) -> Option<f32> {
        self.fall.filter(|f| f.falls).map(|f| -f.side)
    }

    /// 0 on its feet, 1 down on its side.
    pub fn fallen(&self) -> f32 {
        self.fall.map_or(0.0, |f| if f.falls { (f.over[0] / FLAT).clamp(0.0, 1.0) } else { 0.0 })
    }

    /// How hard one that is down still kicks: 1 with all it has, 0 it lies still.
    pub fn fights(&mut self, much: f32) {
        if let Some(f) = &mut self.fall {
            f.fights = much.clamp(0.0, 1.0);
            f.told = 0.0;
        }
    }

    /// How its trunk is rolled over.
    pub(super) fn over(&self) -> f32 {
        self.fall.map_or(0.0, |f| -f.side * (f.over[0] - self.lay)) + self.writhes().lean
    }

    /// Which way up its feet are.
    pub(super) fn stands(&self) -> Quat {
        let over = self.over();
        let part = ease(((over.abs() - 0.25) / 0.7).clamp(0.0, 1.0));
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_z(over * part)
    }

    /// Hit, but on its feet: it goes along with the push and its feet follow.
    pub(super) fn staggers(&mut self, dt: f32) {
        let h = self.plan.hip;
        let Some(f) = &mut self.fall else { return };
        self.at += f.push * dt;
        let fast = f.push.length();
        f.push *= (1.0 - 0.45 * G * dt / fast.max(1e-3)).max(0.0);
        f.time += dt;
        f.since += dt;
        f.told += dt;
        // At first with all it has; and only as long as somebody says that it is still held.
        let holds = f.keeps.is_some() || f.told < 0.5;
        let wild = if f.held && holds { f.fights * ease((2.5 - f.since).clamp(0.0, 1.0)).max(bout(f.since)) } else { 0.0 };
        f.fury = toward(f.fury, wild, 9.0, dt);
        f.pull += (f.side - f.pull).clamp(-7.0 * dt, 7.0 * dt);
        if f.fury < 1e-3 && wild == 0.0 { f.fury = 0.0 }
        // It leans the way it is pushed, and comes back.
        let to = 0.16 * fast / (G * h).sqrt();
        let w = 11.0 * (0.85 / h).max(1.0).sqrt();
        f.over[1] += (w * w * (to - f.over[0]) - 2.0 * w * f.over[1]) * dt;
        f.over[0] += f.over[1] * dt;
        if fast < 1e-3 && f.over[0].abs() + f.over[1].abs() < 1e-3 && f.fury == 0.0 && f.keeps.is_none() {
            self.fall = None;
            return;
        }
        let mut f = *f;
        if let Some(left) = &mut f.keeps {
            *left -= dt;
            if *left <= 0.0 {
                self.topples(&mut f, 0.9);
                self.fall = Some(f);
            } else {
                self.fall = Some(f);
            }
        }
    }

    /// Going down on its side, and lying there.
    pub(super) fn tumbles(&mut self, dt: f32, want: &Intent, ground: &impl Fn(Vec2) -> f32) {
        let Some(mut fall) = self.fall else { return };
        let h = self.plan.hip;
        let under = |p: Vec3| ground(vec2(p.x, p.z));
        let quick = (0.85 / h).max(1.0).sqrt();
        fall.time += dt;
        fall.towed += dt;
        fall.slip *= (-6.0 * dt).exp();
        let mut tow = (self.at - fall.last) / dt.max(1e-6);
        if fall.towed > 0.1 {
            fall.hang = (fall.hang - 0.7 * dt).max(0.0);
            tow = Vec3::ZERO;
            fall.raise = (fall.raise - 3.0 * dt).max(0.0);
        }
        fall.tow += (tow - fall.tow) * (6.0 * dt).min(1.0);
        // Half its width, where it lies on its ribs.
        let wide = [Part::Flank, Part::Shoulder, Part::Rump].iter().map(|&p| self.contacts.get().spots[p as usize][0].1.x).fold(0.10 * h, f32::max);
        let wide = self.plan.legs.iter().map(|l| self.plan.bones[l.upper].head.x.abs() + 0.04 * h).fold(wide, f32::max);
        // It lies on its fur.
        let wide = wide + self.plan.skin.deep;
        let high = 0.85 * h;
        let was = self.at + Vec3::Y * self.dip.0;
        let body = Quat::from_rotation_y(self.yaw);
        // A pole that tips, its legs giving under it.
        let [over, rate] = &mut fall.over;
        let gives = ease((*over / 0.9).clamp(0.0, 1.0));
        let long = high * (1.0 - 0.35 * gives);
        *rate += G / long * (over.sin() + 0.12) * dt;
        *over += *rate * dt;
        if *over > FLAT {
            (*over, *rate) = (FLAT, if *rate > 1.0 { -0.12 * *rate } else { 0.0 });
        }
        let (over, rate) = (*over, *rate);
        let leans = body * vec3(fall.side, 0.0, 0.0);
        // It is off its feet, and then it slides on its side and stops.
        let brake = if over > 1.2 { 0.6 } else { 0.10 } * G;
        fall.push *= (1.0 - brake * dt / fall.push.length().max(1e-3)).max(0.0);
        let tips = if over < FLAT { 0.45 * long * over.cos() * rate } else { 0.0 };
        self.at += (fall.push + leans * tips) * dt;
        self.at.y = toward(self.at.y, under(self.at), 9.0 * quick, dt);
        // Held by the head it hangs down behind, clear of the ground.
        // On a slope it lies as that does, along its trunk and across it.
        let part = ease((over / FLAT).clamp(0.0, 1.0));
        let along = body * Vec3::Z;
        let rises = |way: Vec3| (under(self.at + way * 0.45 * h) - under(self.at - way * 0.45 * h)) / (0.9 * h);
        let (up, aside) = (rises(along).atan(), rises(leans).atan());
        let hangs = 0.30 * h * (-self.pitch - up * part).max(0.0).sin();
        self.lay = toward(self.lay, aside * part, 9.0 * quick, dt);
        self.pitch = toward(self.pitch, -(0.75 * fall.raise).min(1.0) - up * part, 6.0, dt);
        // Its trunk is not right over its middle then: its ground is what is under the trunk.
        let tipped = Quat::from_rotation_x(-up * part) * (Vec3::Y * high);
        let there = self.at + body * tipped.with_y(0.0);
        let fore = [0.35 * h, -0.35 * h].map(|z| under(there + along * z)).iter().sum::<f32>() * 0.5;
        let bed = (under(there).max(fore) - self.at.y) * part + (high - tipped.y);
        let wide = wide * (1.0 + (1.0 / (up.cos() * aside.cos()) - 1.0) * part);
        let now = (long * over.cos()).max(0.0) + wide * over.sin() - high + fall.raise * h + hangs + bed;
        // The hit had bent its legs already.
        self.dip.1 = toward(self.dip.1, 0.0, 12.0 * quick, dt);
        self.drop = toward(self.drop, 0.0, 14.0 * quick, dt);
        self.dip.0 = now.min(self.dip.0 + 2.0 * h * dt);
        self.hush = toward(self.hush, 1.0, 14.0 * quick, dt);
        self.creep = toward(self.creep, 0.0, 10.0, dt);
        self.lean = toward(self.lean, 0.0, 10.0, dt);
        // It fights in bursts, and lies between them.
        fall.since += dt;
        let wild = fall.fights * bout(fall.time);
        let fight = wild * ease((over / FLAT).clamp(0.0, 1.0));
        fall.fury = toward(fall.fury, if fall.held { wild } else { 0.0 }, 9.0, dt);
        // Its legs push it round on its side.
        if over >= FLAT && fall.held {
            self.yaw += fall.side * 0.45 * quick * fall.fury * dt;
        }
        let beat = TAU * 1.9 * quick.min(1.4) * fall.time;
        self.tilts(dt, 0.0, 0.10 + 0.16 * fight * beat.sin());

        fall.last = self.at;
        let spot = self.at + Vec3::Y * self.dip.0;
        let moves = (spot - was) / dt.max(1e-6);
        self.fall = Some(fall);
        let lies = body * Quat::from_rotation_x(self.pitch) * Quat::from_rotation_z(self.over());
        let mid = vec3(0.0, high, -0.05 * h);
        for i in 0..4 {
            let mut f = self.feet[i];
            let front = i < 2;
            let home = self.plan.bones[self.plan.legs[i].foot].tail;
            let below = home.x * fall.side > 0.0;
            // The legs it falls on fold first; the others are lifted off.
            let gone = f.air.is_some() || over > if below { 0.42 } else { 0.30 };
            let (rel, vel) = &mut fall.free[i];
            if !gone {
                *rel = f.toe - spot;
                *vel = -moves;
                f.hold = toward(f.hold, 1.0, 20.0 * quick, dt);
                self.feet[i] = f;
                continue;
            }
            let part = i as f32 * 0.29 + if front { 0.0 } else { 0.4 };
            let (s, c) = (beat + TAU * part).sin_cos();
            // Slack legs: the front ones a little bent, the hind ones drawn up a little and back.
            let slack = if front { vec3(home.x, 0.20 * h, home.z + 0.10 * h) } else { vec3(home.x, 0.16 * h, home.z - 0.10 * h) };
            let goal = slack + vec3(0.0, 0.14 * c + 0.06, 0.34 * s) * h * fight;
            // Dragged along, its legs trail.
            let goal = lies * (goal - mid) + body * Quat::from_rotation_x(self.pitch) * mid - fall.tow.with_y(0.0).clamp_length_max(1.5 * h) * 0.22 * (1.0 - 4.0 * fall.raise).max(0.0);
            let w = (9.0 + 8.0 * fight) * quick;
            *vel += ((goal - *rel) * w * w - *vel * 2.0 * w) * dt;
            *rel += *vel * dt;
            // Limp or not, it gives way to the legs of the one over it.
            if let Some((t, _)) = &self.near {
                let leg = self.plan.legs[i];
                let root = spot + lies * (self.plan.bones[leg.upper].tail - mid);
                let toe = spot + *rel;
                let own = [0.0, 0.25, 0.5, 0.75].into_iter().map(|k| Ball { at: toe.lerp(root, k), wide: 0.05 * h, of: Of::Shank });
                let legs = t.bulk.map(|b| if matches!(b.of, Of::Limb | Of::Shank) { b } else { Ball::default() });
                let off = solid::beside(own, &legs, t.ends[1] - t.ends[0], Vec3::ZERO).clamp_length_max(0.3 * h);
                *vel += off * (20.0 * quick).powi(2) * dt;
            }
            f.toe = spot + *rel;
            let least = under(f.toe) + 0.03 * h;
            if f.toe.y < least {
                f.toe.y = least;
                rel.y = least - spot.y;
                vel.y = vel.y.max(0.0);
            }
            let s = f.air.unwrap_or(0.0);
            f.air = Some(s + (0.5 - s).clamp(-4.0 * dt, 4.0 * dt));
            f.loose = toward(f.loose, 1.0, 12.0 * quick, dt);
            f.roll = toward(f.roll, 0.55 + 0.3 * fight * c, 14.0 * quick, dt);
            f.hold = toward(f.hold, 0.05 + 0.8 * fight * s.max(0.0), 18.0 * quick, dt);
            f.swing = toward(f.swing, 0.05 + 0.8 * fight * (-s).max(0.0), 18.0 * quick, dt);
            f.seen = (f.toe, moves + *vel);
            self.feet[i] = f;
        }
        self.fall = Some(fall);
        self.carry(dt, want, ground);
        self.blows(dt, 0.0);
    }

    /// Feels the ground all round one that lies, every half a leg length.
    pub(super) fn lies_on(&mut self, ground: &impl Fn(Vec2) -> f32) {
        let step = 0.5 * self.plan.hip;
        let from = vec2(self.at.x, self.at.z) - Vec2::splat(3.5 * step);
        self.round = Some((from, std::array::from_fn(|i| ground(from + vec2((i % 8) as f32, (i / 8) as f32) * step))));
    }

    /// How high the ground is under a place near one that lies.
    pub(super) fn ground_at(&self, p: Vec3) -> f32 {
        let Some((from, high)) = &self.round else { return self.at.y };
        let q = ((vec2(p.x, p.z) - *from) / (0.5 * self.plan.hip)).clamp(Vec2::ZERO, Vec2::splat(6.999));
        let (i, f) = (q.as_uvec2(), q.fract());
        let h = |x: u32, y: u32| high[((i.y + y) * 8 + i.x + x) as usize];
        let [a, b] = [0, 1].map(|y| h(0, y) + (h(1, y) - h(0, y)) * f.x);
        a + (b - a) * f.y
    }

    /// The leg of one that goes down gives way to the ground, bone by bone.
    pub(super) fn lies_out(&self, pose: &mut [Joint], i: usize) {
        let b = &self.plan.bones;
        let leg = self.plan.legs[i];
        // Lifted by the neck its legs hang, and trail where they touch the ground.
        let trails = self.fall.map_or(0.0, |f| (4.0 * f.raise).min(1.0));
        let mut at = pose[leg.upper].1;
        for k in [leg.upper, leg.lower, leg.cannon, leg.foot] {
            let bone = b[k].tail - b[k].head;
            let least = self.ground_at(at + pose[k].0 * bone) + 0.03 * self.plan.hip;
            pose[k] = (lifted(pose[k].0, bone, least - at.y, self.yaw, trails), at);
            at += pose[k].0 * bone;
        }
    }

    /// The neck of one that is held and still on its feet.
    fn wrung(&self, mut neck: [f32; 4]) -> [f32; 4] {
        for (to, up) in neck.iter_mut().zip(self.both()[0].neck) {
            *to += up;
        }
        neck
    }

    /// Where the neck of one that lies on its side goes: its head on the ground, lifted when it fights.
    pub(super) fn droops(&self, neck: [f32; 4], ground: &impl Fn(Vec2) -> f32) -> [f32; 4] {
        let Some(fall) = self.fall.filter(|f| f.falls) else { return self.wrung(neck) };
        let part = ease((fall.over[0] / FLAT).clamp(0.0, 1.0));
        let easy = self.plan.easy;
        let [up, w] = self.both();
        let mut to = [0.6 * easy[0] + w.neck[0], 0.6 * easy[1] + w.neck[1], 0.6 * easy[2] + w.neck[2], 0.0];
        let (mut lo, mut hi) = (-0.9f32, 1.1f32);
        // Its neck follows late, so one that thrashes keeps further off.
        let least = (0.10 + 0.08 * w.fury) * self.plan.hip;
        for _ in 0..12 {
            let r = 0.5 * (lo + hi);
            to[3] = r * fall.side;
            let m = self.mouth(to);
            if m.y > ground(vec2(m.x, m.z)) + least { lo = r } else { hi = r }
        }
        let lifts = fall.fights * ((fall.time * 1.7).sin() + 0.4 * (fall.time * 4.1).sin()).max(0.0);
        // It throws its head up and beats it down again.
        let throws = (0.42 + 0.45 * (5.2 * fall.since + 0.4).sin()) * w.fury;
        to[3] = (lo - 0.45 * lifts - throws) * fall.side;
        let mut out = neck;
        for ((o, t), up) in out.iter_mut().zip(to).zip(up.neck) {
            *o += up;
            *o += (t - *o) * part;
        }
        out
    }

    /// The ground stops a head that is beaten down on it.
    pub(super) fn bears(&mut self, ground: &impl Fn(Vec2) -> f32) {
        let Some(fall) = self.fall.filter(|f| f.falls && (f.fury > 0.0 || f.hang > 0.0) && f.over[0] > 0.8) else { return };
        // Its muzzle or its brow, whichever is lower.
        let low = |it: &Self, n: [f32; 4]| {
            let mut pose = vec![(Quat::IDENTITY, Vec3::ZERO); it.plan.bones.len()];
            it.trunk(&mut pose);
            it.head(&mut pose, n);
            let (turn, start) = pose[bone::HEAD];
            let b = it.plan.bones[bone::HEAD];
            [it.plan.mouth, b.tail, b.head].map(|p| start + turn * (p - b.head)).into_iter().min_by(|a, b| a.y.total_cmp(&b.y)).unwrap_or(start)
        };
        for _ in 0..3 {
            let n = self.neck.map(|n| n.0);
            let m = low(self, n);
            let deep = ground(vec2(m.x, m.z)) + 0.02 * self.plan.hip - m.y;
            if deep <= 0.0 {
                return;
            }
            let mut up = n;
            up[3] -= 0.05 * fall.side;
            let gain = (low(self, up).y - m.y) / 0.05;
            let turn = (deep / gain.max(0.2 * self.plan.hip)).min(0.05);
            self.neck[3].0 -= turn * fall.side;
            self.neck[3].1 *= 0.5;
        }
    }

    /// It hangs on by paws and teeth, its hind feet under it on the ground.
    pub(super) fn grips(&mut self, dt: f32, want: &Intent, ground: &impl Fn(Vec2) -> f32) {
        let Some(mut grip) = self.grip else { return };
        let h = self.plan.hip;
        let quick = (0.75 / h).max(1.0).sqrt();
        let under = |p: Vec3| ground(vec2(p.x, p.z));
        if grip.since == 0.0 {
            // What speed it has it brings along.
            let way = flat(self.yaw, 0.0, 1.0);
            grip.speed[0] = vec3(way.x, 0.0, way.y) * self.speed + Vec3::Y * self.dip.1;
            for i in 0..2 {
                grip.off[i] = [self.feet[i].shown() - grip.paws[i], self.feet[i].seen.1 - grip.drift];
            }
            for f in &mut self.feet {
                (f.toe, f.aside) = (f.shown(), [Vec3::ZERO; 2]);
                f.from = f.toe;
                f.late = Late::default();
            }
            for (v, f) in grip.hind.iter_mut().zip(&mut self.feet[2..]) {
                (*v, f.air) = (f.seen.1, f.air.map(|_| 0.0));
            }
            self.speed = 0.0;
        }
        grip.since += dt;
        grip.told += dt;
        let time = grip.since;
        // One that eats gnaws, and now and then pulls up and back.
        let mut bite = grip.bite;
        let back = (self.at - bite).with_y(0.0).normalize_or_zero();
        let pulls = if let Some(t) = &mut grip.tear {
            t.step(dt, h, quick);
            bite += t.off[0];
            t.hard(quick)
        } else if let Some((teeth, _)) = grip.teeth {
            bite = teeth;
            0.0
        } else {
            let (gnaws, pulls) = grip.gnaws(quick);
            bite += Vec3::Y * (0.012 * gnaws + 0.10 * pulls) * h + back * 0.09 * pulls * h;
            pulls
        };

        if let Some(t) = grip.trunk.as_mut().filter(|_| grip.eats) {
            // It eats on the side where it stands, not behind the back.
            t.back = Vec3::ZERO;
        }

        let b = &self.plan.bones;
        let leg = self.plan.legs[0];
        let sh = b[leg.upper].head.with_x(0.0);
        let hip = b[self.plan.legs[2].upper].head.with_x(0.0);
        let arm: f32 = [leg.upper, leg.lower, leg.cannon].iter().map(|&k| b[k].head.distance(b[k].tail)).sum();
        let neck: f32 = [bone::NECK, bone::NAPE].iter().map(|&k| b[k].head.distance(b[k].tail)).sum::<f32>()
            + b[bone::HEAD].head.distance(self.plan.mouth) * 0.8;
        // Paws and mouth before it, its body in line behind them.
        let paws = 0.5 * (grip.paws[0] + grip.paws[1]);
        let mid = vec3(0.0, 0.85 * h, -0.05 * h);
        let aim = paws.lerp(bite, 0.4);
        let hips = self.at + Quat::from_rotation_y(self.yaw) * hip.with_y(0.0);
        let hips = grip.trunk.map_or(hips, |Trunk { ends: [a, b], thick, back, .. }| {
            // Out on the side where it is already, or behind its back, away from the hooves.
            let line = (b - a).with_y(0.0);
            let along = line.normalize_or(Vec3::Z);
            let part = (hips - a).dot(along);
            let away = Vec3::Y.cross(along);
            let out = (hips - a).dot(away);
            let own = self.contacts.get().spots[Part::Rump as usize][0].1.x.abs() + 0.10 * h;
            // Past its ends there is room.
            let past = (part - line.length()).max(-part).max(0.0) / (0.4 * h);
            let least = (thick + own) * (1.0 - past).max(0.0);
            let side = if back.length() > 0.3 { back.dot(away).signum() } else { out.signum() };
            hips + away * side * (least - out * side).max(0.0)
        });
        let off = (aim - hips).with_y(0.0);
        let miss = if off.length() > 0.2 * h { (off.x.atan2(off.z) - self.yaw + PI).rem_euclid(TAU) - PI } else { 0.0 };
        let w = 9.0 * quick;
        grip.speed[1].y += (w * w * miss - 2.0 * w * grip.speed[1].y) * dt;
        let turn = grip.speed[1].y * dt;
        self.yaw += turn;
        let face = Quat::from_rotation_y(self.yaw);
        let way = face * Vec3::Z;
        // Its shoulders are an arm's length from the paws and a neck's from the teeth:
        // a bent one's, that can follow a throat that is torn about.
        let floor = under(self.at);
        let (r, q) = (if grip.eats { 0.62 } else { 0.74 } * arm, 0.80 * neck);
        let flat_of = |p: Vec3| vec2((p - paws).dot(way), p.y - paws.y);
        let to = flat_of(bite);
        let far = to.length().max(1e-3);
        let along = ((far * far + r * r - q * q) / (2.0 * far)).clamp(-r, r);
        let aside = (r * r - along * along).max(0.0).sqrt();
        let (one, two) = (to / far, vec2(-to.y, to.x) / far);
        let (p, n) = (one * along + two * aside, one * along - two * aside);
        let s = if p.x < n.x { p } else { n };
        let mut shoulder = paws + way * s.x.min(-0.25 * r) + Vec3::Y * s.y;
        shoulder.y = shoulder.y.clamp(floor + if grip.eats { 0.62 } else { 0.47 } * h, floor + 1.88 * h);
        if let Some(Trunk { ends: [a, b], thick, .. }) = grip.trunk.filter(|t| t.back.length() < 0.5 && !grip.eats) {
            // Against the flank of one that is taller than it, not in it.
            let away = Vec3::Y.cross((b - a).with_y(0.0).normalize_or(Vec3::Z));
            let out = (shoulder - a).dot(away);
            let side = (hips - a).dot(away).signum();
            let own = self.contacts.get().spots[Part::Shoulder as usize][0].1.x.abs();
            let below = ((a.y.min(b.y) + 1.2 * thick - shoulder.y) / (0.3 * h)).clamp(0.0, 1.0);
            shoulder += away * side * (thick + own - out * side).max(0.0) * below;
        }
        // Its hips stay where its hind legs can push.
        let long = (sh.z - hip.z).max(0.3 * h);
        let sits = if grip.eats { 0.62 } else { (0.62 + 0.25 * ((shoulder.y - floor) / h - 0.6)).clamp(0.62, 0.86) } * hip.y;
        // No higher than the hind feet let them.
        let behind = shoulder - way * long;
        let sits = (2..4).filter(|&i| self.feet[i].air.is_none()).fold(sits, |sits, i| {
            let leg = self.plan.legs[i];
            let long: f32 = [leg.upper, leg.lower, leg.cannon].iter().map(|&k| b[k].head.distance(b[k].tail)).sum();
            let f = self.feet[i].toe;
            let out = (behind - f).with_y(0.0).length();
            sits.min(b[leg.foot].head.y + ((0.95 * long).powi(2) - out * out).max(0.0).sqrt()).max(0.78 * hip.y)
        });
        let rise = ((shoulder.y - floor - sits) / long).clamp(-0.45, 0.88).asin();
        let tilt = -(rise - ((sh.y - hip.y) / long).atan());
        let w = 8.0 * quick;
        grip.speed[1].x += (w * w * (tilt - self.tilt[0]) - 2.0 * w * grip.speed[1].x) * dt;
        self.tilt = [self.tilt[0] + grip.speed[1].x * dt; 2];
        let strain = if grip.eats { 0.12 + 0.10 * pulls } else { 0.16 + 0.05 * (time * 5.0).sin() * (-0.4 * time).exp() };
        self.coil[1] = toward(self.coil[1], strain, 9.0 * quick, dt);
        self.coil[0] = toward(self.coil[0], self.coil[1], 9.0 * quick, dt);
        let turned = face * Quat::from_rotation_x(self.tilt[0]);
        let place = shoulder - turned * (sh - mid);
        let at = place - face * mid.with_y(0.0);
        let goal = vec3(at.x, place.y - mid.y, at.z);
        let spot = self.at + Vec3::Y * self.dip.0;
        // One body is not in the other.
        let own = 1.15 * self.contacts.get().spots[Part::Flank as usize][0].1.x.abs();
        let own = |at: Vec3| [0.0, 0.25, 0.5, 0.75, 1.0].map(|k| (at + face * mid + turned * (hip.lerp(sh, k) - mid), own));
        let clear = |at: Vec3| grip.trunk.map_or(at, |t| {
            let at = t.clears(at, spot + face * mid.with_y(0.0) + turned * (0.5 * (hip + sh) - mid), own);
            // And as it really is, thighs and all.
            let own = self.contacts.get().bulk.iter().filter(|(k, ball)| ball.of == Of::Trunk || ball.of == Of::Limb && *k != self.plan.legs[0].upper && *k != self.plan.legs[1].upper);
            let own = own.map(|(k, ball)| Ball { at: at + face * mid + turned * (b[*k].head + ball.at - mid), ..*ball });
            at + solid::clears(own, &t.bulk, t.ends[1] - t.ends[0])
        });
        let goal = clear(goal);
        let w = 10.0 * quick;
        grip.speed[0] += ((goal - spot) * w * w - (grip.speed[0] - grip.drift) * 2.0 * w) * dt;
        // What comes down on it or swings round shoves it aside.
        let shoved = clear(spot) - spot;
        let hard = 10.0 * quick;
        grip.speed[0] += shoved * hard * hard * dt;
        let mut spot = spot + grip.speed[0] * dt;
        // Far in it, it comes out at once.
        let off = clear(spot) - spot;
        let far = (off.length() / (0.05 * h) - 1.0).clamp(0.0, 1.0);
        if far > 0.0 {
            let way = off.normalize();
            // Nobody is shoved aside faster than it could jump there.
            let most = PUSH * (G * h).sqrt() * dt;
            spot += (off * (far * 12.0 * quick * dt).min(1.0)).clamp_length_max(most);
            grip.speed[0] -= way * (grip.speed[0] - grip.drift).dot(way).min(0.0) * (far * 30.0 * quick * dt).min(1.0);
        }
        // It comes down on its haunches, not through the ground.
        let low = floor + 0.76 * hip.y - (spot.y + (turned * (hip - mid)).y + mid.y);
        if low > 0.0 {
            spot.y += low;
            grip.speed[0].y = grip.speed[0].y.max(0.0);
        }
        self.at = vec3(spot.x, toward(self.at.y, floor, 9.0 * quick, dt), spot.z);
        self.dip = (spot.y - self.at.y, grip.speed[0].y);
        self.drop = toward(self.drop, 0.0, 16.0 * quick, dt);
        self.hush = toward(self.hush, 1.0, 14.0 * quick, dt);
        self.creep = toward(self.creep, 0.0, 8.0, dt);
        self.lean = toward(self.lean, 0.0, 8.0, dt);
        self.pitch = toward(self.pitch, 0.0, 7.0 * quick, dt);

        for i in 0..2 {
            let f = &mut self.feet[i];
            fades(&mut grip.off[i], 24.0 * quick, dt);
            f.toe = grip.paws[i] + grip.off[i][0];
            let least = under(f.toe);
            f.toe.y = f.toe.y.max(least);
            f.air = Some(0.5);
            f.loose = toward(f.loose, 1.0, 16.0 * quick, dt);
            // The paw hooks over what it holds.
            let hooks = if grip.eats { 0.0 } else { 0.45 };
            f.roll = toward(f.roll, hooks, 16.0 * quick, dt);
            (f.hold, f.swing) = (toward(f.hold, if grip.eats { 0.3 } else { 1.0 }, 18.0 * quick, dt), toward(f.swing, 0.2, 18.0 * quick, dt));
        }
        // The hind feet step after the hips, one at a time, unless it is dragged, and no
        // further ahead of them than a leg reaches.
        let goes = (grip.speed[0].with_y(0.0) * 0.10).clamp_length_max(0.60 * h);
        // A shove is no reason for a foot to land somewhere else at once.
        grip.ahead += (goes - grip.ahead) * (30.0 * quick * dt).min(1.0);
        let ahead = grip.ahead;
        let homes = [2, 3].map(|i| {
            let home = b[self.plan.legs[i].foot].tail;
            let wide = if grip.eats { 1.1 } else { 1.35 };
            // Well under its hips, also those of one that stands with its legs behind it.
            let z = home.z.max(hip.z + 0.20 * h) + 0.10 * h;
            let to = self.at + face * vec3(home.x * wide, 0.0, z) + ahead;
            to.with_y(under(to))
        });
        // Pulled along fast, it takes quick short steps.
        let pace = grip.speed[0].with_y(0.0).length() / (G * h).sqrt();
        let takes = 0.17 * (h / 0.75).sqrt() / (1.0 + 0.5 * pace);
        // The joints of its hips, and how long the legs are that hang from them.
        let place = self.at + Vec3::Y * self.dip.0 + face * mid;
        let hung = [2, 3].map(|i| {
            let leg = self.plan.legs[i];
            let long: f32 = [leg.upper, leg.lower, leg.cannon, leg.foot].iter().map(|&k| b[k].head.distance(b[k].tail)).sum();
            (place + face * Quat::from_rotation_x(self.tilt[0]) * (b[leg.upper].head - mid), long)
        });
        for k in 0..2 {
            let other = self.feet[3 - k].air;
            let f = &mut self.feet[2 + k];
            let off = f.toe.distance(homes[k]);
            match f.air {
                None if off > 0.22 * h && (other.is_none() || off > 0.6 * h) => {
                    f.from = f.toe;
                    f.air = Some(0.0);
                    grip.hind[k] = Vec3::ZERO;
                }
                None => {
                    f.roll = toward(f.roll, 0.25, 14.0 * quick, dt);
                    f.hold = toward(f.hold, 0.9, 14.0 * quick, dt);
                    f.swing = toward(f.swing, 0.0, 14.0 * quick, dt);
                }
                Some(s) => {
                    let s = s + dt / takes;
                    let up = s.clamp(0.0, 1.0);
                    let on = (grip.hind[k] * takes).clamp_length_max(1.5 * h) * up * (1.0 - up) * (1.0 - up);
                    f.toe = f.from.lerp(homes[k], ease(up)) + on + Vec3::Y * 0.07 * h * (PI * up).sin();
                    // In the air it goes along with the hip, and is not left behind.
                    let (joint, long) = hung[k];
                    let (off, soft) = ((f.toe - joint).length() / long, 0.10);
                    if off > 1.0 - soft {
                        f.toe = joint + (f.toe - joint) * (1.0 - soft * ((1.0 - soft - off) / soft).exp()) / off;
                    }
                    f.toe.y = f.toe.y.max(under(f.toe));
                    f.roll = toward(f.roll, 0.6 * (PI * up).sin(), 24.0 * quick, dt);
                    (f.hold, f.swing) = (toward(f.hold, 0.0, 20.0 * quick, dt), toward(f.swing, 0.8, 20.0 * quick, dt));
                    f.air = (s < 1.0).then_some(s);
                }
            }
        }
        self.feet_beside(dt, 2, ground);
        for f in &mut self.feet {
            f.seen = (f.shown(), (f.shown() - f.seen.0) / dt.max(1e-6));
        }
        if (bite - grip.last - grip.drift * dt).length() > 0.05 * h && grip.since > 2.0 * dt {
            // Teeth do not jump to another place either.
            grip.lag[0] -= bite - grip.last;
        }
        fades(&mut grip.lag, 12.0 * quick, dt);
        grip.last = bite;
        let aside = match grip.tear {
            // With the teeth of one cheek, then of the other.
            Some(t) if !t.hauls => 0.32 * if t.had % 2 == 0 { 1.0 } else { -1.0 },
            Some(t) => -0.22 * t.off[0].dot(Vec3::Y.cross(t.way).normalize_or(Vec3::X)) / (SHAKES * h),
            None if grip.teeth.is_some() => grip.teeth.map_or(0.0, |t| t.1),
            None if grip.eats => 0.25,
            None => 0.0,
        };
        grip.neck = self.bites(dt, bite + grip.lag[0], aside, grip.neck);
        self.blows(dt, 0.0);
        self.alarm = toward(self.alarm, want.alarm, 6.0, dt);
        self.grip = Some(grip);
        if grip.told >= 0.1 {
            self.lets_go();
            for f in &mut self.feet {
                f.toe.y = under(f.toe);
                f.late.off[0] = f.seen.0 - f.toe;
            }
        }
    }

    /// It lets go, and its forefeet come down together under its shoulders. Left where
    /// they held on, one would hang in the air until its turn to step.
    fn lets_go(&mut self) {
        if self.grip.take().is_none() {
            return;
        }
        for (i, f) in self.feet.iter_mut().enumerate() {
            // They swing out ahead on the way down, not in under its shoulders.
            let ahead = if i < 2 { Quat::from_rotation_y(self.yaw) * Vec3::Z * (G * self.plan.hip).sqrt() * 2.5 } else { Vec3::ZERO };
            f.late.was = Some((f.toe, f.seen.1 + ahead, None));
            if i < 2 {
                let home = self.plan.bones[self.plan.legs[i].foot].tail;
                f.toe = self.at + Quat::from_rotation_y(self.yaw) * home.with_y(0.0);
            }
            f.toe.y = f.toe.y.min(self.at.y);
            f.late.off[0] = f.seen.0 - f.toe;
            f.air = None;
        }
        self.speed = 0.0;
        self.walks = false;
    }

    /// Bends the neck so that the mouth is at `to`, the head turned aside by `tips`.
    fn bites(&mut self, dt: f32, to: Vec3, aside: f32, was: Option<([f32; 4], [[f32; 2]; 4])>) -> Option<([f32; 4], [[f32; 2]; 4])> {
        let shown = self.neck.map(|x| x.0);
        let mut n = was.map_or(shown, |w| w.0);
        let ease = self.plan.easy;
        // A few steps along the slope of the miss, each kept small.
        for _ in 0..if was.is_some() { 3 } else { 40 } {
            let mouth = self.mouth(n);
            let miss = to - mouth;
            let e = 0.02;
            let mut slope = [Vec3::ZERO; 4];
            for (k, s) in slope.iter_mut().enumerate() {
                let mut m = n;
                m[k] += e;
                *s = (self.mouth(m) - mouth) / e;
            }
            // Damped least squares, drawn a little to an easy neck.
            let damp = (0.05 * self.plan.hip).powi(2);
            let mut a = bevy_math::Mat3::from_diagonal(Vec3::splat(damp));
            for s in slope {
                a += bevy_math::Mat3::from_cols(s * s.x, s * s.y, s * s.z);
            }
            let y = a.inverse() * miss;
            let least = [-0.9, -0.8, -1.0, -1.3];
            let most = [1.5, 1.2, 1.3, 1.3];
            // Only as far as it helps, or it would tremble at the end of its reach.
            let costs = |n: [f32; 4], mouth: Vec3| {
                let bent: f32 = (0..3).map(|k| (n[k] - ease[k]).powi(2)).sum();
                mouth.distance_squared(to) + (0.02 * self.plan.hip).powi(2) * bent
            };
            let now = costs(n, mouth);
            let mut part = 1.0;
            for _ in 0..5 {
                let mut m = n;
                for k in 0..4 {
                    let rest = if k < 3 { 0.02 * (ease[k] - n[k]) } else { 0.0 };
                    m[k] = (n[k] + part * (slope[k].dot(y) + rest).clamp(-0.3, 0.3)).clamp(least[k], most[k]);
                }
                if costs(m, self.mouth(m)) < now {
                    n = m;
                    break;
                }
                part *= 0.4;
            }
        }
        self.cocked = toward(self.cocked, aside, 6.0, dt);
        // It goes there from where it was, and then stays with it.
        let mut off = was.map_or([0, 1, 2, 3].map(|k| [shown[k] - n[k], self.neck[k].1]), |w| w.1);
        if let Some((old, _)) = was {
            // Another way of bending there is not taken at once.
            for k in 0..4 {
                let turn = n[k] - old[k];
                off[k][0] -= turn - turn.clamp(-8.0 * dt, 8.0 * dt);
            }
        }
        let rate = 16.0 / (self.plan.hip / 0.75).sqrt();
        for k in 0..4 {
            let [x, v] = &mut off[k];
            settles(x, v, 0.0, rate, dt);
            let now = n[k] + *x;
            self.neck[k] = (now, (now - shown[k]) / dt.max(1e-6));
        }
        Some((n, off))
    }
}
