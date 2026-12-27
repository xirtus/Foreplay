//! Reaching for anything within reach, with the whole body.
//!
//! One person reached with either hand for sixty places round them, from the floor to over the
//! head, and stood still meanwhile (CMU Graphics Lab motion capture database,
//! mocap.cs.cmu.edu, made with funding from NSF EIA-0196217; subject 144, takes 22 to 25).
//! They stand in `reach.bin`, those of the right hand turned into left ones. For any other
//! place [`crate::invent`] makes a new movement out of the nearest of them, so knees, hips and
//! back do their part as that person's did. The hand is then brought to just where it is to
//! be, and what is missing is shared out over back and arm by how willingly each joint gives
//! ([`crate::comfort`]).
//!
//! Left out one after the other and made anew from all others, the hand lands within 2 cm of
//! the real one before it is corrected (half of them; nine of ten within 5 cm), and the joints
//! differ by 7 degrees. Two reaches of that person for places less than 5 cm apart differ by
//! 9 degrees (half of eight pairs), so a made one is as like the real one as they are each
//! other.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_motion::{own, reach::Reach, skeleton::Globals};
//! let sk = own::skeleton();
//! let reach = Reach::new(&sk).unwrap();
//! // The wrist to a shelf: from between the feet, facing +Z, +X on the left.
//! let plan = reach.plan(Vec3::new(-0.3, 1.5, 0.6), None);
//! assert_eq!(plan.hand, 1);
//! let mut g = Globals::default();
//! reach.pose(&plan, plan.touches(), &mut g);
//! let hand = g.pos[sk.find(&["RightHand"]).unwrap()];
//! assert!(hand.distance(plan.to) < 0.005);
//! ```

use crate::comfort::Body;
use crate::invent::{Family, Mix, Shape, Take};
use crate::own::smooth;
use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Quat, Vec2, Vec3};
use std::sync::OnceLock;

/// How much a place may change before the reach is another one (m), and how unlike two reaches
/// for the same place are: those with which reaches that are left out come out best.
const WIDE: f32 = 0.4;
const LOOSE: f32 = 0.05;
/// Leg of the skeleton that the reaches are written on (m).
const LEG: f32 = 0.84;
/// How much too far back the ankles are in the takes (m, on that skeleton). In everybody that
/// was looked at in that database they are, for the skeleton was fitted to markers on the
/// skin: who stands there has the hips 11.1 cm ahead of the ankles and the knees 8.2. X-rays of
/// 136 people who stood on a scale say 6.2 and 2.4 (Hasegawa and others 2017,
/// doi 10.1111/joa.12586). As recorded they lean forward like a board.
const BACK: f32 = 0.06;
/// Further ahead than this nobody reaches without a step (m, for a person of 1.75 m): the
/// furthest recorded reach went 0.90 m, nine of ten less than this.
const FAR: f32 = 0.84;
/// Where to stop before a thing: nine of ten recorded wrists went further than that from between
/// the feet, so nobody has to stretch for it.
const STANDS: f32 = 0.67;

/// All joints of [`crate::own::skeleton`] but the ends, in its order.
const JOINTS: usize = 23;
/// In the midst of all that they reached for, from between the ankles of the takes.
const USUAL: [f32; 3] = [0.0, 1.1, 0.75];
/// How many arms' lengths from the shoulder of one that stands knees need not bend for it, and
/// from where on they bend as in the takes: in those nobody crouches for anything that is
/// nearer than 1.47.
const NEAR: [f32; 2] = [1.05, 1.45];

/// The reaches as they were recorded, of the left hand.
fn learned() -> &'static Family<3> {
    static ALL: OnceLock<Family<3>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut rest = include_bytes!("reach.bin").strip_prefix(b"FPREACH1").expect("reach.bin");
        let mut two = |rest: &mut &[u8]| {
            let (a, b) = rest.split_at(2);
            *rest = b;
            [a[0], a[1]]
        };
        let count = u16::from_le_bytes(two(&mut rest));
        let takes = (0..count).map(|_| {
            let [x, y, z, touch, end] = std::array::from_fn(|_| {
                let ([a, b], [c, d]) = (two(&mut rest), two(&mut rest));
                f32::from_le_bytes([a, b, c, d])
            });
            let pictures = u16::from_le_bytes(two(&mut rest));
            let shapes = (0..pictures).map(|_| {
                let mut three = |by: f32| Vec3::from_array(std::array::from_fn(|_| f32::from(i16::from_le_bytes(two(&mut rest))) * by));
                let rot = (0..JOINTS).map(|_| Quat::from_scaled_axis(three(std::f32::consts::PI / 32767.0))).collect();
                Shape { rot, hips: three(1e-4) }
            });
            Take { at: [x, y, z], shapes: shapes.collect(), fps: 15.0, keys: vec![0.0, touch, end] }
        });
        Family::new(takes.collect(), [WIDE; 3], LOOSE).expect("reach.bin")
    })
}

/// One reach.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// 0 the left hand, 1 the right one.
    pub hand: usize,
    /// Where the wrist goes.
    pub to: Vec3,
    /// What it is made of. It is strange as well when something is nearer than people like to
    /// stand; the elbow then bends.
    pub mix: Mix,
    /// How far from there the hand stays, because it cannot get any nearer.
    pub short: f32,
    /// How much of the takes' crouch it needs, 0 to 1.
    bends: f32,
    /// How far the hand of the mix would miss.
    off: Vec3,
}

impl Plan {
    /// Seconds from the start until the hand is there.
    #[must_use]
    pub fn touches(&self) -> f32 {
        self.mix.keys[1]
    }

    /// Seconds from the start until the body stands again.
    #[must_use]
    pub fn ends(&self) -> f32 {
        self.mix.keys[2]
    }
}

/// A body that reaches.
#[derive(Debug)]
pub struct Reach {
    sk: Skeleton,
    body: Body,
    /// The joints that the takes have, on this skeleton.
    joints: Vec<usize>,
    /// The other side of each of those.
    twins: Vec<usize>,
    hands: [usize; 2],
    feet: [usize; 2],
    /// From the low back to the hand, and from the hip to the foot.
    arms: [Vec<usize>; 2],
    legs: [Vec<usize>; 2],
    /// The joints of the shoulders.
    shoulders: [usize; 2],
    /// From the shoulder to the wrist.
    arm: f32,
    /// Where the feet stand on the floor, whatever it reaches for: x and z.
    stance: [Vec2; 2],
    /// Against the skeleton of the takes.
    size: f32,
}

impl Reach {
    /// `None` for a skeleton with other names than [`crate::own::skeleton`].
    #[must_use]
    pub fn new(sk: &Skeleton) -> Option<Self> {
        let of = crate::own::skeleton();
        let names: Vec<String> = of.names.iter().filter(|n| !n.ends_with("End")).cloned().collect();
        let f = |n: &str| sk.find(&[n]);
        let joints = names.iter().map(|n| f(n)).collect::<Option<Vec<_>>>()?;
        let twins = names.iter().map(|n| {
            let twin = n.strip_prefix("Left").map(|r| format!("Right{r}")).or_else(|| n.strip_prefix("Right").map(|r| format!("Left{r}")));
            names.iter().position(|m| *m == *twin.as_ref().unwrap_or(n))
        });
        let body = Body::human(sk);
        let (hands, feet) = ([f("LeftHand")?, f("RightHand")?], [f("LeftFoot")?, f("RightFoot")?]);
        let low = f("Spine1")?;
        let arms = hands.map(|h| body.chain(low, h));
        let legs = [body.chain(f("LeftLeg")?, feet[0]), body.chain(f("RightLeg")?, feet[1])];
        let size = (sk.offsets[f("LeftShin")?].length() + sk.offsets[feet[0]].length()) / LEG;
        let shoulders = [f("LeftArm")?, f("RightArm")?];
        let arm = sk.offsets[f("LeftForeArm")?].length() + sk.offsets[hands[0]].length();
        let mut out = Self { sk: sk.clone(), stance: [Vec2::ZERO; 2], shoulders, arm, body, joints, twins: twins.collect::<Option<_>>()?, hands, feet, arms, legs, size };
        // Halfway between that of a left and of a right hand's reach.
        let mix = learned().mix(&USUAL);
        let mut g = Globals::default();
        out.mixed(&Plan { hand: 0, to: Vec3::ZERO, mix, short: 0.0, bends: 1.0, off: Vec3::ZERO }, 0.0, &mut g);
        let [l, r] = out.feet.map(|f| g.pos[f]);
        let (x, z) = (0.5 * (l.x - r.x), 0.5 * (l.z + r.z) + BACK * size);
        out.stance = [Vec2::new(x, z), Vec2::new(-x, z)];
        Some(out)
    }

    /// How to bring a wrist to `to`: from between the feet on the floor, facing +Z, +X to the
    /// left. Without a `hand` it takes the one that people would.
    #[must_use]
    pub fn plan(&self, to: Vec3, hand: Option<usize>) -> Plan {
        let hand = hand.unwrap_or(usize::from(to.x < 0.0));
        let own = to * Vec3::new(if hand == 1 { -1.0 } else { 1.0 }, 1.0, 1.0) / self.size + Vec3::Z * BACK;
        let mut plan = Plan { hand, to, mix: learned().mix(&own.to_array()), short: 0.0, bends: 1.0, off: Vec3::ZERO };
        let mut g = Globals::default();
        self.mixed(&plan, 0.0, &mut g);
        plan.bends = smooth((to.distance(g.pos[self.shoulders[hand]]) / self.arm - NEAR[0]) / (NEAR[1] - NEAR[0]));
        self.mixed(&plan, plan.touches(), &mut g);
        plan.off = to - g.pos[self.hands[hand]];
        self.pose(&plan, plan.touches(), &mut g);
        plan.short = to.distance(g.pos[self.hands[hand]]);
        plan
    }

    /// The same for a place on the hand that is `along` metres from the wrist towards the
    /// fingertips: a palm at about 0.09, fingertips at 0.17.
    #[must_use]
    pub fn touch(&self, to: Vec3, along: f32, hand: Option<usize>) -> Plan {
        let mut plan = self.plan(to, hand);
        let mut g = Globals::default();
        for _ in 0..6 {
            self.pose(&plan, plan.touches(), &mut g);
            let hand = self.hands[plan.hand];
            let tip = g.pos[hand] + g.rot[hand] * Vec3::X * if plan.hand == 1 { -along } else { along };
            // From where the wrist was asked to be, or it would run away from what is too far.
            let next = plan.to + (to - tip) * 0.8;
            plan = self.plan(next, Some(plan.hand));
            if tip.distance(to) < 0.002 {
                break;
            }
        }
        plan
    }

    /// How much of the way that the hips go in the takes is left out: only a crouch is spared,
    /// not a stretch.
    fn spared(plan: &Plan, goes: Vec3) -> f32 {
        (1.0 - plan.bends) * smooth(-goes.y / 0.05)
    }

    /// The body as the takes have it.
    fn mixed(&self, plan: &Plan, t: f32, g: &mut Globals) {
        let shape = learned().shape(&plan.mix, t);
        let mut rot = vec![Quat::IDENTITY; self.sk.len()];
        let stands = learned().shape(&plan.mix, 0.0).hips;
        let goes = shape.hips - stands;
        let spared = Self::spared(plan, goes);
        let mut hips = (stands + goes * (1.0 - spared) - Vec3::Z * BACK) * self.size;
        if plan.hand == 1 {
            hips.x = -hips.x;
        }
        for (i, &j) in self.joints.iter().enumerate() {
            rot[j] = if plan.hand == 1 {
                let q = shape.rot[self.twins[i]];
                Quat::from_xyzw(q.x, -q.y, -q.z, q.w)
            } else {
                shape.rot[i]
            };
        }
        self.sk.fk(hips, &rot, g);
    }

    /// The body `t` seconds into it. From [`Plan::touches`] on the hand may stay as long as it
    /// likes: go on with `t` when it leaves. Joints of this body that the takes do not have
    /// are left straight.
    pub fn pose(&self, plan: &Plan, t: f32, g: &mut Globals) {
        self.mixed(plan, 0.0, g);
        let stood = self.feet.map(|f| (g.pos[f].y, g.rot[f]));
        let hips = [0.0, t].map(|t| learned().shape(&plan.mix, t).hips);
        let spared = Self::spared(plan, hips[1] - hips[0]);
        self.mixed(plan, t, g);
        // Feet stand where they always do and never slide; heels come up for a crouch.
        for (((leg, foot), (low, flat)), at) in self.legs.iter().zip(self.feet).zip(stood).zip(self.stance) {
            let to = Vec3::new(at.x, low + (g.pos[foot].y - low).max(0.0) * (1.0 - spared), at.y);
            let by = g.rot[foot].slerp(flat, spared) * g.rot[foot].inverse();
            self.body.reach(g, leg, foot, to, &[foot]);
            self.body.spin(g, foot, by);
        }
        let [begins, touches, ends] = [0, 1, 2].map(|k| plan.mix.keys[k]);
        let part = if t < touches { (t - begins) / (touches - begins) } else { (ends - t) / (ends - touches) };
        let hand = self.hands[plan.hand];
        let part = smooth(part.clamp(0.0, 1.0));
        // With nothing to add as well: what is not comfortable gives way a little, and that from
        // the first moment on.
        let to = if t == touches { plan.to } else { g.pos[hand] + plan.off * part };
        self.body.reach(g, &self.arms[plan.hand], hand, to, &[]);
    }

    /// How near back and neck are to the end of what they can: what [`crate::give::Give`] asks for.
    #[must_use]
    pub fn strain(&self, g: &Globals) -> [f32; 2] {
        [1..4, 4..7].map(|part| self.joints[part].iter().map(|j| self.body.pain(g, *j)).fold(0.0, f32::max))
    }

    /// When to come into a reach for a body that is somewhere else already: the moment on the
    /// way there at which it is most like that. Who just had a hand on something goes from
    /// there straight to the next thing, and does not stand up first.
    #[must_use]
    pub fn enter(&self, plan: &Plan, now: &Globals) -> f32 {
        let mut g = Globals::default();
        let mut best = (f32::MAX, 0.0);
        for i in 0..=12 {
            let t = plan.touches() * 0.75 * i as f32 / 12.0;
            self.mixed(plan, t, &mut g);
            // Hips and back count, and the hand that goes.
            let trunk: f32 = self.joints[..7].iter().map(|&j| g.pos[j].distance_squared(now.pos[j])).sum();
            let hand = self.hands[plan.hand];
            let off = trunk + 0.5 * g.pos[hand].distance_squared(now.pos[hand]);
            if off < best.0 {
                best = (off, t);
            }
        }
        best.1
    }

    /// How far the feet have to go before the hand gets there without strain. Zero if it does
    /// from where they are.
    #[must_use]
    pub fn steps(&self, to: Vec3) -> Vec3 {
        let flat = Vec3::new(to.x, 0.0, to.z);
        if flat.length() < FAR * self.size && self.plan(to, None).short < 0.01 {
            return Vec3::ZERO;
        }
        flat - flat.normalize_or(Vec3::Z) * (STANDS * self.size).min(flat.length())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::{Flow, Holds};
    use crate::give::Give;
    use crate::own;

    fn hand(g: &Globals, sk: &Skeleton, name: &str) -> Vec3 {
        g.pos[sk.find(&[name]).unwrap()]
    }

    /// Each recorded reach made anew from all others, against what the person did.
    #[test]
    fn a_reach_that_was_left_out_comes_out_as_the_person_did_it() {
        let all = learned().takes();
        assert_eq!(all.len(), 60);
        let sk = own::skeleton();
        let reach = Reach::new(&sk).unwrap();
        let place = |s: &Shape| {
            let mut rot = vec![Quat::IDENTITY; sk.len()];
            reach.joints.iter().zip(&s.rot).for_each(|(&j, q)| rot[j] = *q);
            let mut g = Globals::default();
            sk.fk(s.hips, &rot, &mut g);
            hand(&g, &sk, "LeftHand")
        };
        let (mut miss, mut turn) = (vec![], vec![]);
        for out in 0..all.len() {
            let rest = all.iter().enumerate().filter(|(i, _)| *i != out).map(|(_, t)| t.clone()).collect();
            let family = Family::new(rest, [WIDE; 3], LOOSE).unwrap();
            let mix = family.mix(&all[out].at);
            let (made, real) = (family.shape(&mix, mix.keys[1]), all[out].shape(all[out].keys[1]));
            miss.push(place(&made).distance(place(&real)));
            turn.push(made.rot.iter().zip(&real.rot).map(|(a, b)| a.angle_between(*b).to_degrees()).sum::<f32>() / JOINTS as f32);
        }
        miss.sort_by(f32::total_cmp);
        turn.sort_by(f32::total_cmp);
        println!("the hand misses by {:.3} m, nine of ten by {:.3}; joints {:.1} degrees, {:.1}", miss[30], miss[54], turn[30], turn[54]);
        assert!(miss[30] < 0.025 && miss[54] < 0.065, "{} {}", miss[30], miss[54]);
        assert!(turn[30] < 7.5 && turn[54] < 13.0, "{} {}", turn[30], turn[54]);
    }

    #[test]
    fn it_touches_what_it_reaches_for_and_its_feet_stand() {
        let sk = own::skeleton();
        let reach = Reach::new(&sk).unwrap();
        let mut g = Globals::default();
        let mut most = 0.0f32;
        for x in [-0.45, -0.15, 0.2, 0.5] {
            for y in [0.25, 0.6, 1.0, 1.4, 1.7] {
                for z in [0.45, 0.6, 0.7] {
                    let to = Vec3::new(x, y, z);
                    let plan = reach.plan(to, None);
                    if Vec3::new(x, 0.0, z).length() > FAR {
                        continue;
                    }
                    reach.pose(&plan, 0.0, &mut g);
                    let feet = ["LeftFoot", "RightFoot"].map(|n| hand(&g, &sk, n));
                    for i in 0..=30 {
                        reach.pose(&plan, plan.ends() * i as f32 / 30.0, &mut g);
                        for (n, was) in ["LeftFoot", "RightFoot"].iter().zip(feet) {
                            let off = (hand(&g, &sk, n) - was) * Vec3::new(1.0, 0.0, 1.0);
                            assert!(off.length() < 0.012, "{to}: {n} slides {} m", off.length());
                        }
                    }
                    reach.pose(&plan, plan.touches(), &mut g);
                    most = most.max(hand(&g, &sk, ["LeftHand", "RightHand"][plan.hand]).distance(to));
                }
            }
        }
        println!("the hand is {most} m off at most");
        assert!(most < 0.01, "{most}");
    }

    /// One thing after another all round, as asked at any moment: never a jerk, never a
    /// moment in which it could fall.
    #[test]
    fn it_goes_from_one_thing_to_the_next() {
        let sk = own::skeleton();
        let reach = Reach::new(&sk).unwrap();
        let (mut flow, mut give) = (Flow::new(&sk).unwrap(), Give::new(&sk).unwrap());
        let (dt, mut g) = (1.0 / 60.0, Globals::default());
        let to = [[0.3, 0.3, 0.55], [0.35, 1.6, 0.5], [-0.3, 1.1, 0.6], [-0.1, 0.35, 0.65], [0.45, 0.9, 0.4]].map(Vec3::from_array);
        let mut shown: Vec<Globals> = vec![];
        for (k, to) in to.into_iter().enumerate() {
            let plan = reach.plan(to, None);
            let mut t = if k == 0 { 0.0 } else { reach.enter(&plan, shown.last().unwrap()) };
            let mut near = f32::MAX;
            for _ in 0..200 {
                reach.pose(&plan, t.min(plan.touches()), &mut g);
                let there = smooth((1.0 - (plan.touches() - t) / 0.15).clamp(0.0, 1.0));
                let mut hands = [0.0; 2];
                hands[plan.hand] = there;
                let asked = g.clone();
                flow.body(&sk, dt, &Holds::default(), &mut g);
                give.step(&sk, dt, reach.strain(&asked), &mut g);
                flow.arms_as(&sk, dt, hands, &asked, &mut g);
                assert!(flow.margin() > -0.02, "it could fall: {}", flow.margin());
                near = near.min(hand(&g, &sk, ["LeftHand", "RightHand"][plan.hand]).distance(to));
                shown.push(g.clone());
                t += dt;
                if t > plan.touches() + 0.45 {
                    break;
                }
            }
            assert!(near < 0.02, "it gets no nearer than {near} m to {to}");
        }
        // A skater who does tricks: 1 to 1.7, the arms 4.
        for (name, most) in [("Head", 1.7), ("Chest", 1.7), ("LeftForeArm", 5.0), ("RightForeArm", 5.0)] {
            let j = sk.find(&[name]).unwrap();
            let rate = |a: &Globals, b: &Globals| {
                let q = b.rot[j] * a.rot[j].inverse();
                (if q.w < 0.0 { -q } else { q }).to_scaled_axis() / dt
            };
            let jump = shown.windows(3).map(|w| (rate(&w[1], &w[2]) - rate(&w[0], &w[1])).length()).fold(0.0, f32::max);
            println!("{name} changes by {jump:.2} rad/s from picture to picture at most");
            assert!(jump < most, "{name}: {jump}");
        }
    }

    #[test]
    fn a_fingertip_gets_there_too() {
        let sk = own::skeleton();
        let reach = Reach::new(&sk).unwrap();
        let mut g = Globals::default();
        for to in [[0.3, 0.3, 0.7], [-0.4, 1.7, 0.6], [0.1, 1.1, 0.75]].map(Vec3::from_array) {
            let plan = reach.touch(to, 0.17, None);
            reach.pose(&plan, plan.touches(), &mut g);
            let tip = hand(&g, &sk, ["LeftHandEnd", "RightHandEnd"][plan.hand]);
            assert!(tip.distance(to) < 0.01, "{} m off {to}", tip.distance(to));
        }
    }

    #[test]
    fn it_steps_up_to_what_is_too_far() {
        let sk = own::skeleton();
        let reach = Reach::new(&sk).unwrap();
        assert_eq!(reach.steps(Vec3::new(0.2, 1.1, 0.6)), Vec3::ZERO);
        let far = Vec3::new(1.0, 1.1, 3.0);
        assert!(reach.plan(far, None).short > 1.0);
        let step = reach.steps(far);
        let left = reach.plan(far - step, None);
        assert!(left.short < 0.01, "{step} leaves {} m", left.short);
        assert!(step.length() > 2.0 && step.length() < 3.1, "{step}");
    }
}
