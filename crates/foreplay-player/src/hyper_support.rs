// SPDX-License-Identifier: MPL-2.0
//! Mounted stance correction. Mirrors the foot-placement role of the
//! mannequin's IK chains. Foreplay samples the same floor as the capsule,
//! preserving authored swing and correcting only supported contacts.
use super::*;
use foreplay_core::motion_warping::solve_two_bone_leg_ik;
use foreplay_player::hyper::session::Campaign;

#[derive(Clone, Copy)]
struct Leg {
    hip: usize,
    knee: usize,
    ankle: usize,
    ball: usize,
    heel_point: Vec3,
    toe_point: Vec3,
}
pub(super) struct Support {
    hands: [Option<Hand>; 2],
    legs: [Leg; 2],
    // 0 pelvis and upper body; 1..=3 left, 4..=6 right.
    groups: Vec<usize>,
}
#[derive(Clone, Copy)]
struct Contact {
    target: Vec3,
    tilt: Quat,
    lower: f32,
}
fn origin(m: Mat4) -> Vec3 {
    m.w_axis.truncate()
}

impl Support {
    pub(super) fn bind(rig: &Rig) -> Result<Self, String> {
        let find = |key: &str| {
            rig.clips[0]
                .joint_names
                .iter()
                .position(|s| s.eq_ignore_ascii_case(key))
                .ok_or_else(|| format!("Missing support joint {key}"))
        };
        let inverse = |j| {
            rig.bindings
                .iter()
                .find(|(i, _)| *i == j)
                .map(|(_, m)| *m)
                .ok_or("support bind")
        };
        let leg = |suffix| -> Result<Leg, String> {
            let hip = find(&format!("thigh_{suffix}"))?;
            let knee = find(&format!("calf_{suffix}"))?;
            let ankle = find(&format!("foot_{suffix}"))?;
            let ball = find(&format!("ball_{suffix}"))?;
            if rig.parents[knee] != hip as i32
                || rig.parents[ankle] != knee as i32
                || rig.parents[ball] != ankle as i32
            {
                return Err("Incompatible leg chain".into());
            }
            let sole = |j| -> Result<Vec3, String> {
                let inv = inverse(j)?;
                // Derive each sole probe from its own inverse bind. Project
                // vertically in mesh bind space, never joint-local Y.
                Ok(inv.transform_point3(origin(inv.inverse()).with_y(0.)))
            };
            Ok(Leg {
                hip,
                knee,
                ankle,
                ball,
                heel_point: sole(ankle)?,
                toe_point: sole(ball)?,
            })
        };
        let legs = [leg("l")?, leg("r")?];
        let mut groups = vec![0; rig.parents.len()];
        for i in 1..groups.len() {
            groups[i] = groups[rig.parents[i] as usize];
            for (k, l) in legs.iter().enumerate() {
                if let Some(j) = [l.hip, l.knee, l.ankle].iter().position(|&b| i == b) {
                    groups[i] = 3 * k + j + 1
                }
            }
        }
        Ok(Self {
            legs,
            groups,
            hands: [Hand::bind(rig, -1.), Hand::bind(rig, 1.)],
        })
    }

    fn contact(leg: Leg, world: &[Mat4], y: f32, floor: &impl Fn(Vec3) -> f32) -> Contact {
        let ankle = origin(world[leg.ankle]);
        let heel = world[leg.ankle].transform_point3(leg.heel_point);
        let toe = world[leg.ball].transform_point3(leg.toe_point);
        let mut result = Contact {
            target: ankle,
            tilt: Quat::IDENTITY,
            lower: 0.,
        };
        // Swing feet keep their source arc. Do not reach for a floor on
        // the other side of a drop or lift a shoe onto a vertical wall.
        let contact = (1. - (heel.y.min(toe.y) - y - 0.035) / 0.09).clamp(0., 1.);
        if contact == 0. {
            return result;
        }
        let (a, b) = (floor(heel), floor(toe));
        if (a - y).abs() > 0.235 || (b - y).abs() > 0.235 || !(a + b).is_finite() {
            return result;
        }
        let along = (toe - heel).with_y(0.);
        let tilt = if along.length() > 0.07 {
            let slope = (b - a).atan2(along.length()).clamp(-0.46, 0.46);
            Quat::from_axis_angle(along.cross(Vec3::Y).normalize(), slope * contact)
        } else {
            Quat::IDENTITY
        };
        let height = |p: Vec3| ankle.y + (tilt * (p - ankle)).y;
        let lift = (a - height(heel)).max(b - height(toe)).clamp(-0.22, 0.24);
        result.target.y += lift * contact;
        result.tilt = tilt;
        result.lower = (result.target.y - ankle.y).clamp(-0.14, 0.);
        result
    }
    pub(super) fn apply(&self, world: &mut [Mat4], feet: Vec3, floor: impl Fn(Vec3) -> f32) {
        let contacts = self.legs.map(|l| Self::contact(l, world, feet.y, &floor));
        let lower = Vec3::Y * contacts[0].lower.min(contacts[1].lower);
        let mut map = [Mat4::from_translation(lower); 7];
        for (i, (leg, c)) in self.legs.iter().zip(contacts).enumerate() {
            let [a, b, d] = [leg.hip, leg.knee, leg.ankle].map(|i| origin(world[i]));
            let hi = a + lower;
            let u = b - a;
            let v = d - b;
            let axis = (d - a).normalize_or_zero();
            let mut pole = u - axis * u.dot(axis);
            if pole.length_squared() < 1e-6 {
                pole = world[0].x_axis.truncate()
            }
            let solution = solve_two_bone_leg_ik(hi, c.target, pole, u.length(), v.length());
            let kn = solution.knee_pos;
            let ft = solution.foot_pos;
            let rotate =
                |p: Vec3, to: Vec3, q: Quat| Mat4::from_rotation_translation(q, to - q * p);
            let swing =
                |from: Vec3, to: Vec3| Quat::from_rotation_arc(from.normalize(), to.normalize());
            map[3 * i + 1] = rotate(a, hi, swing(u, kn - hi));
            map[3 * i + 2] = rotate(b, kn, swing(v, ft - kn));
            map[3 * i + 3] = rotate(d, ft, c.tilt);
        }
        if map.iter().all(|m| m.is_finite()) {
            for (m, g) in world.iter_mut().zip(&self.groups) {
                *m = map[*g] * *m
            }
        }
    }
}

impl HyperActor {
    /// Apply foot support to the same world matrices consumed by skinning,
    /// in-hand props and the shadow caster, before the only palette upload.
    pub(crate) fn prepare_player(
        &mut self,
        q: &Queue,
        clip: Mat4,
        eye: Vec3,
        game: &Campaign,
        speed: f32,
        seconds: f64,
    ) {
        let feet = game.player.position;
        let support = (game.player.mode == foreplay_physics::expedition::Mode::Grounded
            && !game.player.mounted
            && !game.riding())
        .then_some(&game.floor);
        let speed = if game.player.mounted { 0. } else { speed };
        self.prepare_on(q, clip, eye, feet, game.yaw, speed, seconds, support)
    }
}

#[cfg(test)]
impl Support {
    pub(super) fn verify(&self, world: &[Mat4]) {
        let lengths = |w: &[Mat4]| {
            self.legs.map(|leg| {
                let [a, b, c] = [leg.hip, leg.knee, leg.ankle].map(|i| origin(w[i]));
                [a.distance(b), b.distance(c)]
            })
        };
        let lengths0 = lengths(world);
        for slope in [0., 0.20, -0.25] {
            let mut out = world.to_vec();
            let height = |p: Vec3| p.x * slope;
            self.apply(&mut out, Vec3::ZERO, height);
            let lengths1 = lengths(&out);
            for (a, b) in lengths0
                .into_iter()
                .flatten()
                .zip(lengths1.into_iter().flatten())
            {
                assert!((a - b).abs() < 0.0001)
            }
            for l in &self.legs {
                let heel = out[l.ankle].transform_point3(l.heel_point);
                let toe = out[l.ball].transform_point3(l.toe_point);
                let closest = (heel.y - height(heel)).min(toe.y - height(toe));
                eprintln!("slope {slope} support residual {closest:.4}");
                assert!(closest.abs() < 0.015);
            }
        }
        let mut drop = world.to_vec();
        self.apply(&mut drop, Vec3::ZERO, |_| -3.);
        assert!(
            drop.iter()
                .zip(world)
                .all(|(a, b)| a.abs_diff_eq(*b, 0.001))
        );
    }
}

/// Cable grip. Orient the wrist using the authored palm plane and curl
/// each finger around the 33 mm grip, with the thumb on its opposite side.
struct Hand {
    shoulder: usize,
    elbow: usize,
    chain: Vec<(usize, usize)>,
    wrist: usize,
    fingers: [[usize; 3]; 5],
    side: f32,
    members: Vec<usize>,
}
impl Hand {
    fn bind(rig: &Rig, side: f32) -> Option<Self> {
        let suffix = if side < 0. { "l" } else { "r" };
        let joint = |key: &str| {
            let name = format!("{key}_{suffix}");
            rig.clips[0]
                .joint_names
                .iter()
                .position(|n| n.eq_ignore_ascii_case(&name))
        };
        let wrist = joint("hand")?;
        let mut fingers = [[0; 3]; 5];
        for (row, key) in fingers
            .iter_mut()
            .zip(["index", "middle", "ring", "pinky", "thumb"])
        {
            for (i, j) in row.iter_mut().enumerate() {
                *j = joint(&format!("{key}_0{}", i + 1))?;
            }
        }
        let mut members = vec![wrist];
        for (i, &p) in rig.parents.iter().enumerate().skip(wrist + 1) {
            if members.contains(&(p as usize)) {
                members.push(i)
            }
        }
        let shoulder = joint("upperarm")?;
        let elbow = joint("lowerarm")?;
        let mut group = vec![0; rig.parents.len()];
        let mut chain = Vec::new();
        for i in 1..group.len() {
            group[i] = if i == shoulder {
                1
            } else if i == elbow {
                2
            } else {
                group[rig.parents[i] as usize]
            };
            if group[i] > 0 {
                chain.push((i, group[i] - 1));
            }
        }
        Some(Self {
            shoulder,
            elbow,
            chain,
            wrist,
            fingers,
            side,
            members,
        })
    }
    fn close(&self, w: &mut [Mat4], bar: Vec3, up: Vec3, amount: f32) {
        let pivot = origin(w[self.wrist]);
        let ahead = up.cross(bar);
        let aim = (up + ahead * 0.22).normalize();
        let to_finger = origin(w[self.fingers[1][0]]) - pivot;
        let width = origin(w[self.fingers[0][0]]) - origin(w[self.fingers[3][0]]);
        if to_finger.length_squared() < 1e-6 || width.cross(to_finger).length_squared() < 1e-8 {
            return;
        }
        let q = Quat::from_rotation_arc(to_finger.normalize(), aim);
        let across = (q * width).reject_from_normalized(aim).normalize();
        let correction = Quat::from_rotation_arc(across, bar * (-self.side)) * q;
        let rot = Quat::IDENTITY.slerp(correction.normalize(), amount);
        let m = Mat4::from_rotation_translation(rot, pivot - rot * pivot);
        for &i in &self.members {
            w[i] = m * w[i];
        }
        for (digit, chain) in self.fingers.iter().enumerate() {
            for (k, &index) in chain.iter().enumerate() {
                let pivot = origin(w[index]);
                let current = if k < 2 {
                    origin(w[chain[k + 1]]) - pivot
                } else {
                    w[index].x_axis.truncate() * -self.side
                };
                if current.length_squared() < 1e-9 {
                    continue;
                }
                let down = -up;
                let target = if digit == 4 {
                    [
                        ahead * 0.6 + bar * (-self.side),
                        ahead + down * 0.5,
                        ahead + up * 0.4,
                    ][k]
                } else {
                    [ahead, ahead * 0.65 + down, down - ahead * 0.25][k]
                };
                let turn = Quat::IDENTITY.slerp(
                    Quat::from_rotation_arc(current.normalize(), target.normalize()),
                    amount,
                );
                let mat = Mat4::from_rotation_translation(turn, pivot - turn * pivot);
                for &i in &chain[k..] {
                    w[i] = mat * w[i]
                }
            }
        }
    }
}
impl Support {
    pub(super) fn close_hands(&self, w: &mut [Mat4], bar: Vec3, amount: f32) {
        for h in self.hands.iter().flatten() {
            h.close(w, bar, Vec3::Y, amount)
        }
    }
}

impl Hand {
    /// Swing both arm segments rigidly about the elbow solution and take
    /// twist helpers with their parent. The fingertips keep their own pivots.
    fn reach(&self, w: &mut [Mat4], target: Vec3, pole: Vec3) {
        let [a, b, c] = [self.shoulder, self.elbow, self.wrist].map(|i| origin(w[i]));
        let goal = solve_two_bone_leg_ik(a, target, pole, a.distance(b), b.distance(c));
        let turn = |p: Vec3, q: Vec3, from: Vec3, to: Vec3| {
            let r = Quat::from_rotation_arc(from.normalize(), to.normalize());
            Mat4::from_rotation_translation(r, q - r * p)
        };
        let maps = [
            turn(a, a, b - a, goal.knee_pos - a),
            turn(b, goal.knee_pos, c - b, goal.foot_pos - goal.knee_pos),
        ];
        if maps.iter().all(|m| m.is_finite()) {
            for &(i, j) in &self.chain {
                w[i] = maps[j] * w[i];
            }
        }
    }
}
impl Support {
    /// The mounted fishing rod has its handle centered at Z=0 and a
    /// 149.11 cm tip, measured in the local coordinates of mesh 7547.
    pub(super) fn rod(&self, w: &[Mat4], axis: Vec3) -> Option<Mat4> {
        let hand = self.hands[1].as_ref()?;
        let wrist = origin(w[hand.wrist]);
        let finger = origin(w[hand.fingers[1][0]]);
        let side = axis.cross(Vec3::Y).normalize();
        let grip = wrist.lerp(finger, 0.84) + side * 0.021;
        let down = side.cross(axis);
        Some(Mat4::from_cols(
            (-down * 0.01).extend(0.),
            (side * 0.01).extend(0.),
            (axis * 0.01).extend(0.),
            grip.extend(1.),
        ))
    }
    pub(super) fn angle_rod(&self, w: &mut [Mat4], axis: Vec3) {
        let [Some(left), Some(right)] = &self.hands else {
            return;
        };
        let side = axis.cross(Vec3::Y).normalize();
        let forward = axis.with_y(0.).normalize();
        let shoulder = (origin(w[left.shoulder]) + origin(w[right.shoulder])) * 0.5;
        let wrist = shoulder + side * 0.13 + forward * 0.39 - Vec3::Y * 0.33;
        right.reach(w, wrist, side * 0.58 - Vec3::Y);
        right.close(w, -axis, side.cross(axis), 1.);
        let support = wrist + axis * 0.1 - side * 0.14 + Vec3::Y * 0.025;
        left.reach(w, support, -side * 0.62 - Vec3::Y);
        left.close(w, axis, side.cross(axis), 1.);
    }
}

// Fernbank uses the same mounted sole probes as the render IK. Cache a
// compact actor-space curve per clip, so contact detection never reads back
// a rendered frame or re-evaluates a full skeleton per simulation tick.
use crate::fernbank_micro_realism::footsteps::{Cycle, SAMPLES, Soles, Steps, mix};

const DIRECTIONS: [&str; 6] = [
    "walk_left",
    "walk_right",
    "walk_back",
    "jog_left",
    "jog_right",
    "jog_back",
];

pub(super) struct FootCurves {
    forward: [Option<Cycle>; 2],
    directional: [Option<Cycle>; 6],
}

impl Support {
    fn cycle(&self, clip: &mut MountedMotion, world: &mut [Mat4]) -> Option<Cycle> {
        let mut samples = [[[0.; 3]; 2]; SAMPLES];
        for (i, pair) in samples.iter_mut().enumerate() {
            clip.sample_world(clip.duration * i as f64 / SAMPLES as f64, true, world)
                .ok()?;
            *pair = self.legs.map(|leg| {
                let heel = world[leg.ankle].transform_point3(leg.heel_point);
                let toe = world[leg.ball].transform_point3(leg.toe_point);
                heel.lerp(toe, 0.5).with_y(heel.y.min(toe.y)).to_array()
            });
        }
        Cycle::from_samples(samples)
    }
}

impl HyperActor {
    pub(crate) fn prepare_fernbank_curves(&mut self) {
        let rig = &mut self.rig;
        if rig.fernbank_curves.is_some() {
            return;
        }
        let Some(support) = rig.performance.support.as_ref() else {
            return;
        };
        let [_, walk, run] = rig.clips.as_mut_slice() else {
            return;
        };
        let mut world = vec![Mat4::IDENTITY; rig.parents.len()];
        rig.fernbank_curves = Some(Box::new(FootCurves {
            forward: [walk, run].map(|clip| support.cycle(clip, &mut world)),
            directional: DIRECTIONS.map(|name| support.cycle(rig.extra.get_mut(name)?, &mut world)),
        }));
    }

    pub(crate) fn fernbank_soles(
        &mut self,
        steps: &mut Steps,
        dt: f32,
        velocity: Vec3,
        yaw: f32,
    ) -> Option<(usize, Soles)> {
        let rig = &mut self.rig;
        let [_, walk, run] = rig.clips.as_mut_slice() else {
            return None;
        };
        let speed = velocity.with_y(0.).length();
        let [slow, fast] = rig.speeds;
        let running = ((speed - slow) / (fast - slow)).clamp(0., 1.);
        let curves = rig.fernbank_curves.as_ref()?;
        let [walk_curve, run_curve] = &curves.forward;
        let period = |duration: f64, curve: &Option<Cycle>| {
            duration / curve.as_ref().map_or(1., |c| c.strides)
        };
        let rate = gait_rate(
            speed,
            rig.speeds,
            running,
            period(walk.duration, walk_curve),
            period(run.duration, run_curve),
        );
        let stride = steps.advance(dt, rate);
        rig.fernbank_phase = Some(stride);
        let (s, c) = yaw.sin_cos();
        let ahead = velocity.x * s - velocity.z * c;
        let side = velocity.x * c + velocity.z * s;
        let dir = if side.abs() > ahead.abs() {
            Some(usize::from(side > 0.))
        } else if ahead < 0. {
            Some(2)
        } else {
            None
        };
        if let Some(i) = dir {
            let n = i + if speed > 3.4 { 3 } else { 0 };
            if rig.extra.contains_key(DIRECTIONS[n]) {
                let curve = curves.directional[n].as_ref()?;
                return Some((n + 1, curve.sample(curve.phase(stride))));
            }
        }
        let sample = |curve: &Cycle| curve.sample(curve.phase(stride));
        let soles = match (walk_curve, run_curve) {
            (Some(a), Some(b)) => Some(mix(sample(a), sample(b), running)),
            (Some(a), None) if running == 0. => Some(sample(a)),
            (None, Some(b)) if running == 1. => Some(sample(b)),
            _ => None,
        }?;
        Some((0, soles))
    }
}

impl FootCurves {
    pub(super) fn phases(&self, stride: f64, role: &str) -> [f64; 3] {
        let at = |c: &Option<Cycle>| c.as_ref().map_or(stride.fract(), |c| c.phase(stride));
        let directional = DIRECTIONS
            .iter()
            .position(|&name| name == role)
            .map_or(stride.fract(), |i| at(&self.directional[i]));
        [at(&self.forward[0]), at(&self.forward[1]), directional]
    }
}
