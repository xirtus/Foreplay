//! Breakdancing: footwork, handstands on hopping hands, windmills, headspins, freezes and flips.
//!
//! Two minutes of real breakdancers stand in `breaking.bin` (subjects 85, 89 and 90 of the Carnegie
//! Mellon motion capture database, mocap.cs.cmu.edu, free for any use; funded by NSF EIA-0196217),
//! with a mark for every part of the body that carries weight: feet, hands, head, shoulders, elbows,
//! back, hips, knees. A recording is a few centimetres to 25 off the floor where somebody is upside
//! down, and every body is built differently, so nothing is played as it was recorded:
//! [`Breaking::new`] puts each of these parts on the floor for one body, once, and holds hands and
//! feet where they stand.
//!
//! ```
//! use foreplay_motion::{breaking::{Breaking, Round}, own, skeleton::Globals};
//! let sk = own::skeleton();
//! let breaking = Breaking::new(&sk).unwrap();
//! let mut g = Globals::default();
//! // A second into the headspin.
//! breaking.pose(Round::Headspin, 1.0, &mut g);
//! let head = g.pos[sk.find(&["HeadEnd"]).unwrap()];
//! assert!(head.y < 0.06, "{head}");
//! assert!(g.pos[0].y > 0.4);
//! ```

use crate::own::smooth;
use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Quat, Vec3};

/// Pictures a second in `breaking.bin`.
const FPS: f32 = 30.0;
/// Joints a picture has: all of [`crate::own::skeleton`] but the ends of head, hands and toes.
const JOINTS: usize = 23;
/// Length of thigh and shin of that skeleton (m).
const LEG: f32 = 0.84;
/// How high an ankle is at least, in heights of the ball of the foot.
const HEEL: f32 = 2.6;
/// Pictures over which a hand or foot is brought to its place on the floor, and let go again.
const EASES: f32 = 4.0;

/// One recorded round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Round {
    /// Six-step and other footwork on hands and feet.
    Footwork,
    /// Handstand, hopping on both hands, legs kicking.
    HandHops,
    /// Legs swung round under the hands.
    Helicopter,
    /// From a handstand onto the head, round, and into a freeze on the shoulder.
    Headspin,
    /// Half a minute of everything.
    Long,
    /// Handsprings and turns between the footwork.
    Flips,
    /// Spins that stop on one hand.
    OneHand,
    /// Round over back and shoulders, legs wide.
    Windmill,
}

impl Round {
    pub const ALL: [Self; 8] = [Self::Footwork, Self::HandHops, Self::Helicopter, Self::Headspin, Self::Long, Self::Flips, Self::OneHand, Self::Windmill];
}

/// What can carry weight, in the order of the marks: which joint, and how high it is over the floor
/// then (m, for [`crate::own::skeleton`]).
const PARTS: [(&str, f32); 16] = [
    ("LeftToeBase", 0.025),
    ("RightToeBase", 0.025),
    ("LeftFoot", 0.08),
    ("RightFoot", 0.08),
    ("LeftHand", 0.045),
    ("RightHand", 0.045),
    ("HeadEnd", 0.02),
    ("LeftArm", 0.065),
    ("RightArm", 0.065),
    ("Chest", 0.12),
    ("LeftLeg", 0.10),
    ("RightLeg", 0.10),
    ("LeftShin", 0.06),
    ("RightShin", 0.06),
    ("LeftForeArm", 0.045),
    ("RightForeArm", 0.045),
];
const TOES: usize = 0;
const HANDS: usize = 4;
const TRUNK: usize = 6;
const KNEES: usize = 12;

/// One picture.
#[derive(Clone, Debug)]
struct Shape {
    hips: Vec3,
    /// Turns in the world.
    rot: Vec<Quat>,
    /// Which of [`PARTS`] carry weight.
    on: u16,
}

/// What this body does in each round.
#[derive(Clone, Debug)]
pub struct Breaking {
    sk: Skeleton,
    rounds: Vec<Vec<Shape>>,
}

/// The joints of an arm or leg, and what is fixed to the floor.
struct Limb {
    joints: [usize; 3],
    part: usize,
}

impl Breaking {
    /// `None` for a skeleton with other names than [`crate::own::skeleton`].
    #[must_use]
    pub fn new(sk: &Skeleton) -> Option<Self> {
        let own = crate::own::skeleton();
        let find = |n: &str| sk.find(&[n]);
        let joints: Vec<usize> = own.names.iter().enumerate().filter(|(j, _)| own.parents.contains(&Some(*j))).map(|(_, n)| find(n)).collect::<Option<_>>()?;
        debug_assert_eq!(joints.len(), JOINTS);
        let mut parts = [(0, 0.0); 16];
        let k = (sk.offsets[find("LeftShin")?].length() + sk.offsets[find("LeftFoot")?].length()) / LEG;
        for (p, (n, high)) in parts.iter_mut().zip(PARTS) {
            *p = (find(n)?, high * k);
        }
        let limb = |a, b, c, part| Some(Limb { joints: [find(a)?, find(b)?, find(c)?], part });
        let limbs = [
            limb("LeftLeg", "LeftShin", "LeftFoot", TOES)?,
            limb("RightLeg", "RightShin", "RightFoot", TOES + 1)?,
            limb("LeftArm", "LeftForeArm", "LeftHand", HANDS)?,
            limb("RightArm", "RightForeArm", "RightHand", HANDS + 1)?,
        ];
        let mut rest = include_bytes!("breaking.bin").strip_prefix(b"FPBREAK1")?;
        let mut two = || {
            let (a, b) = rest.split_at(2);
            rest = b;
            [a[0], a[1]]
        };
        let count = u16::from_le_bytes(two());
        let mut rounds = vec![];
        for _ in 0..count {
            let pictures = u16::from_le_bytes(two());
            let mut round = vec![];
            for _ in 0..pictures {
                let mut three = |by: f32| Vec3::from_array(std::array::from_fn(|_| f32::from(i16::from_le_bytes(two())) * by));
                let mut local = vec![Quat::IDENTITY; sk.len()];
                for j in &joints {
                    local[*j] = Quat::from_scaled_axis(three(std::f32::consts::PI / 32767.0));
                }
                let hips = three(2e-4) * k;
                let mut g = Globals::default();
                sk.fk(hips, &local, &mut g);
                round.push(Shape { hips, rot: g.rot, on: u16::from_le_bytes(two()) });
            }
            lands(sk, &parts, &limbs, &mut round);
            rounds.push(round);
        }
        Some(Self { sk: sk.clone(), rounds })
    }

    /// How long a round is (s).
    #[must_use]
    pub fn seconds(&self, round: Round) -> f32 {
        (self.rounds[round as usize].len() - 1) as f32 / FPS
    }

    /// The body `t` seconds into a round, over a floor at 0. Returns which parts carry weight:
    /// feet, hands, and anything else.
    pub fn pose(&self, round: Round, t: f32, g: &mut Globals) -> [bool; 5] {
        let all = &self.rounds[round as usize];
        let at = (t * FPS).clamp(0.0, (all.len() - 1) as f32);
        let (i, share) = ((at as usize).min(all.len() - 2), at - (at as usize).min(all.len() - 2) as f32);
        let (a, b) = (&all[i], &all[i + 1]);
        g.rot.clear();
        g.rot.extend(a.rot.iter().zip(&b.rot).map(|(a, b)| a.slerp(*b, share)));
        places(&self.sk, a.hips.lerp(b.hips, share), g);
        let on = if share < 0.5 { a.on } else { b.on };
        [on & 0b101 != 0, on & 0b1010 != 0, on & 0x10 != 0, on & 0x20 != 0, on >> TRUNK != 0]
    }
}

/// Where the joints are, from their turns in the world.
fn places(sk: &Skeleton, hips: Vec3, g: &mut Globals) {
    g.pos.resize(sk.len(), hips);
    for j in 0..sk.len() {
        g.pos[j] = sk.parents[j].map_or(hips, |up| g.pos[up] + g.rot[up] * sk.offsets[j]);
    }
}

/// A smooth line through what is known: `(value, how sure)` for each picture.
fn line(known: &[(Vec3, f32)], wide: f32) -> Vec<Vec3> {
    let far = (wide * 3.0) as isize;
    (0..known.len() as isize)
        .map(|i| {
            // Where nothing is known nearby, look further.
            let mut w = wide;
            loop {
                let far = (far as f32 * w / wide) as isize;
                let (mut sum, mut all) = (Vec3::ZERO, 0.0);
                for d in -far..=far {
                    if let Some((v, sure)) = usize::try_from(i + d).ok().and_then(|n| known.get(n)) {
                        let by = sure * (-0.5 * (d as f32 / w).powi(2)).exp();
                        sum += *v * by;
                        all += by;
                    }
                }
                if all > 0.05 || w > 200.0 {
                    return sum / all.max(1e-6);
                }
                w *= 1.6;
            }
        })
        .collect()
}

/// Puts everything that carries weight on the floor, and holds hands and feet where they stand.
fn lands(sk: &Skeleton, parts: &[(usize, f32); 16], limbs: &[Limb; 4], round: &mut [Shape]) {
    let n = round.len();
    let mut shown: Vec<Globals> = round
        .iter()
        .map(|s| {
            let mut g = Globals { pos: vec![], rot: s.rot.clone() };
            places(sk, s.hips, &mut g);
            g
        })
        .collect();
    // The whole body up or down, so that what carries it is on the floor: the lowest of head, back
    // and shoulders if there is one, else the middle of what hands and feet ask for, which can bend.
    let known: Vec<(Vec3, f32)> = round
        .iter()
        .zip(&shown)
        .map(|(s, g)| {
            let asks = |k: usize| parts[k].1 - g.pos[parts[k].0].y;
            if let Some(most) = (TRUNK..KNEES).filter(|k| s.on >> k & 1 == 1).map(asks).reduce(f32::max) {
                return (Vec3::Y * most, 1.0);
            }
            let (mut sum, mut all) = (0.0, 0.0);
            for k in (0..TRUNK).filter(|k| s.on >> k & 1 == 1) {
                let sure = if k >= HANDS { 0.4 } else { 0.15 };
                sum += asks(k) * sure;
                all += sure;
            }
            (Vec3::Y * sum / f32::max(all, 1e-6), all)
        })
        .collect();
    let ups = line(&known, 2.5);
    // Never through the floor with any of them.
    let deep: Vec<f32> = shown.iter().zip(&ups).map(|(g, up)| (TRUNK..KNEES).map(|k| parts[k].1 - g.pos[parts[k].0].y - up.y).fold(0.0, f32::max)).collect();
    for (f, (s, g)) in round.iter_mut().zip(&mut shown).enumerate() {
        let near = (f.saturating_sub(6)..(f + 7).min(n)).map(|i| deep[i] * smooth(1.0 - i.abs_diff(f) as f32 / 7.0)).fold(0.0, f32::max);
        let up = ups[f] + Vec3::Y * near;
        s.hips += up;
        g.pos.iter_mut().for_each(|p| *p += up);
        for k in TRUNK..16 {
            if g.pos[parts[k].0].y - parts[k].1 > 0.04 {
                s.on &= !(1 << k);
            }
        }
    }
    for limb in limbs {
        let (j, high) = parts[limb.part];
        let hand = limb.part >= HANDS;
        let mark = if hand { 1 << limb.part } else { 0b101 << limb.part };
        // How far the part is moved, and how much a hand lies flat, in each picture.
        let mut moves = vec![Vec3::ZERO; n];
        let mut flat = vec![0.0f32; n];
        let mut i = 0;
        while i < n {
            if round[i].on & mark == 0 {
                i += 1;
                continue;
            }
            let end = (i..n).find(|f| round[*f].on & mark == 0).unwrap_or(n);
            // Where it stands: the middle of where it was. What really slides or turns on the spot
            // goes along slowly.
            let path: Vec<(Vec3, f32)> = (i..end).map(|f| (shown[f].pos[j], 1.0)).collect();
            let mid = path.iter().map(|p| p.0).sum::<Vec3>() / path.len() as f32;
            let far = path.iter().map(|p| (p.0 - mid).with_y(0.0).length()).fold(0.0, f32::max);
            let slides = smooth((far - 0.06) / 0.08);
            let soft = line(&path, 5.0);
            for f in i..end {
                let to = mid.lerp(soft[f - i], slides).with_y(high);
                moves[f] = to - shown[f].pos[j];
                flat[f] = 1.0;
            }
            // Eased in before and out after.
            for d in 1..=EASES as usize {
                let w = smooth(1.0 - d as f32 / (EASES + 1.0));
                if i >= d && round[i - d].on & mark == 0 && w > flat[i - d] {
                    (moves[i - d], flat[i - d]) = (moves[i] * w, w);
                }
                if end - 1 + d < n && round[end - 1 + d].on & mark == 0 && w > flat[end - 1 + d] {
                    (moves[end - 1 + d], flat[end - 1 + d]) = (moves[end - 1] * w, w);
                }
            }
            i = end;
        }
        for f in 0..n {
            let g = &mut shown[f];
            let mut to = g.pos[limb.joints[2]] + moves[f];
            // Never through the floor.
            to.y += (high * 0.9 - (g.pos[j].y + moves[f].y)).max(0.0);
            if !hand {
                // The heel stays over the floor: the foot comes up on its ball.
                let up = high * HEEL - to.y;
                if up > 0.0 {
                    let ankle = limb.joints[2];
                    let was = -(g.rot[ankle] * sk.offsets[j]);
                    let long = was.length();
                    let y = (was.y + up).min(long * 0.97);
                    let now = was.with_y(0.0).normalize_or(Vec3::Z) * (long * long - y * y).sqrt() + Vec3::Y * y;
                    g.rot[ankle] = (Quat::from_rotation_arc(was / long, now / long) * g.rot[ankle]).normalize();
                    to += now - was;
                }
            }
            bends(sk, g, limb.joints, to);
            swings_clear(sk, g, limb.joints, parts[if hand { limb.part + 10 } else { limb.part + KNEES }].1);
            if hand && flat[f] > 0.0 {
                // The palm goes to the floor, over the wrist.
                let palm = g.rot[j] * Vec3::NEG_Y;
                let down = Quat::from_rotation_arc(palm, Vec3::NEG_Y);
                g.rot[j] = (Quat::IDENTITY.slerp(down, flat[f]) * g.rot[j]).normalize();
            }
        }
    }
    for (s, g) in round.iter_mut().zip(shown) {
        s.rot = g.rot;
    }
}

/// Brings the end of an arm or leg to `to`: the middle joint bends about the axis it is bent about,
/// and then the whole limb swings there. What hangs on it keeps its turn in the world.
fn bends(sk: &Skeleton, g: &mut Globals, [a, b, c]: [usize; 3], to: Vec3) {
    let (l1, l2) = (sk.offsets[b].length(), sk.offsets[c].length());
    let (root, mid, end) = (g.pos[a], g.pos[b], g.pos[c]);
    let far = (to - root).length().clamp((l1 - l2).abs() + 0.05, (l1 + l2) * 0.998);
    let open = |d: f32| ((l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)).clamp(-1.0, 1.0).acos();
    let (up, low) = (mid - root, end - mid);
    // A straight knee bends forwards and a straight elbow back.
    let ahead = if sk.offsets[b].y.abs() > sk.offsets[b].x.abs() { Vec3::X } else { Vec3::Y * -sk.offsets[b].x.signum() };
    let own = g.rot[a] * ahead;
    let axis = up.cross(low).normalize_or(own);
    let bend = open((end - root).length()) - open(far);
    let q = Quat::from_axis_angle(axis, bend);
    g.rot[b] = (q * g.rot[b]).normalize();
    let end = mid + q * low;
    let swing = Quat::from_rotation_arc((end - root).normalize_or(Vec3::NEG_Y), (to - root).normalize_or(Vec3::NEG_Y));
    g.rot[a] = (swing * g.rot[a]).normalize();
    g.rot[b] = (swing * g.rot[b]).normalize();
    g.pos[b] = root + g.rot[a] * sk.offsets[b];
    let was = g.pos[c];
    g.pos[c] = g.pos[b] + g.rot[b] * sk.offsets[c];
    // Toes, palm and fingers come along.
    for i in c + 1..sk.len() {
        let mut up = sk.parents[i];
        while up.is_some_and(|u| u > c) {
            up = sk.parents[up.unwrap()];
        }
        if up == Some(c) {
            let by = g.pos[c] - was;
            g.pos[i] += by;
        }
    }
}

/// Turns a limb about the line between its ends until the knee or elbow is `high` over the floor.
fn swings_clear(sk: &Skeleton, g: &mut Globals, [a, b, c]: [usize; 3], high: f32) {
    let axis = (g.pos[c] - g.pos[a]).normalize_or(Vec3::Y);
    let lack = high * 0.8 - g.pos[b].y;
    if lack <= 0.0 {
        return;
    }
    let out = (g.pos[b] - g.pos[a]).reject_from_normalized(axis);
    let up = Vec3::Y.reject_from_normalized(axis);
    let (r, steep) = (out.length(), up.length());
    if r * steep < 1e-3 {
        return;
    }
    // Its height goes with the cosine of the angle to straight up.
    let now = (out.dot(up) / (r * steep)).clamp(-1.0, 1.0);
    let want = (now + lack / (r * steep)).min(1.0).acos();
    let side = if out.cross(up).dot(axis) < 0.0 { -1.0 } else { 1.0 };
    let q = Quat::from_axis_angle(axis, side * (now.acos() - want));
    g.rot[a] = (q * g.rot[a]).normalize();
    g.rot[b] = (q * g.rot[b]).normalize();
    g.pos[b] = g.pos[a] + g.rot[a] * sk.offsets[b];
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small, tall, and with long arms: whatever carries weight is on the floor, hands and feet that
    /// stand there stay there, nothing jumps.
    #[test]
    fn what_carries_weight_stays_on_the_floor() {
        let own = crate::own::skeleton();
        let mut long = own.clone();
        for n in ["LeftForeArm", "LeftHand", "RightForeArm", "RightHand"] {
            let j = long.find(&[n]).unwrap();
            long.offsets[j] *= 1.08;
        }
        for (name, sk) in [("own", own.clone()), ("small", own.scaled(0.86)), ("tall", own.scaled(1.1)), ("long arms", long)] {
            let b = Breaking::new(&sk).unwrap();
            for round in Round::ALL {
                let mut off = vec![];
                let mut worst = [(0.0f32, 0); 16];
                let mut sunk = [(0.0f32, 0); 16];
                let (mut slid, mut steps) = (vec![], 0.0f32);
                let mut was: Option<(Globals, u16)> = None;
                let mut deep = 0.0f32;
                for (f, s) in b.rounds[round as usize].iter().enumerate() {
                    let mut g = Globals::default();
                    b.pose(round, f as f32 / FPS, &mut g);
                    for (k, (n, high)) in PARTS.iter().enumerate() {
                        let j = sk.find(&[n]).unwrap();
                        if s.on >> k & 1 == 1 && k != 2 && k != 3 {
                            off.push((g.pos[j].y - high).abs());
                            if (g.pos[j].y - high).abs() > worst[k].0 { worst[k] = ((g.pos[j].y - high).abs(), f); }
                        }
                        deep = deep.max(-g.pos[j].y);
                        if -g.pos[j].y > sunk[k].0 { sunk[k] = (-g.pos[j].y, f); }
                        if let Some((w, on)) = &was {
                            if s.on & on & 1 << k != 0 && (HANDS..TRUNK).contains(&k) {
                                slid.push(g.pos[j].distance(w.pos[j]) * FPS);
                            }
                        }
                    }
                    if let Some((w, _)) = &was {
                        for j in 0..sk.len() {
                            steps = steps.max(g.pos[j].distance(w.pos[j]) * FPS);
                        }
                    }
                    was = Some((g, s.on));
                }
                off.sort_by(f32::total_cmp);
                slid.sort_by(f32::total_cmp);
                let nine = |v: &[f32]| v.get(v.len() * 9 / 10).copied().unwrap_or(0.0);
                if name == "own" { for k in 0..16 { if worst[k].0 > 0.05 || sunk[k].0 > 0.02 { println!("   {} off {:.0} at {}, sunk {:.0} at {}", PARTS[k].0, worst[k].0 * 1e3, worst[k].1, sunk[k].0 * 1e3, sunk[k].1); } } }
                println!("{name} {round:?}: off the floor {:.0} mm (nine of ten), {:.0} at most; deepest {:.0}; hands slide {:.2} m/s; fastest {steps:.1} m/s", nine(&off) * 1e3, off.last().unwrap_or(&0.0) * 1e3, deep * 1e3, nine(&slid));
            }
        }
    }
}
