// SPDX-License-Identifier: MPL-2.0
//! Retarget mounted Hyper locomotion and combat poses to the SupraSurfer rigs.

use super::*;

// Alternate target spellings occur in the locally mounted donor GLBs.
const JOINTS: &[(&str, &str)] = &[
    ("Hips", "pelvis"),
    ("Spine02", "spine_01"),
    ("Spine01", "spine_03"),
    ("Spine", "spine_05"),
    ("Neck", "neck_01"),
    ("neck", "neck_01"),
    ("Head", "head"),
    ("LeftShoulder", "clavicle_l"),
    ("LeftArm", "upperarm_l"),
    ("LeftForeArm", "lowerarm_l"),
    ("LeftHand", "hand_l"),
    ("RightShoulder", "clavicle_r"),
    ("RightArm", "upperarm_r"),
    ("RightForeArm", "lowerarm_r"),
    ("RightHand", "hand_r"),
    ("LeftUpLeg", "thigh_l"),
    ("LeftLeg", "calf_l"),
    ("LeftFoot", "foot_l"),
    ("LeftToeBase", "ball_l"),
    ("RightUpLeg", "thigh_r"),
    ("RightLeg", "calf_r"),
    ("RightFoot", "foot_r"),
    ("RightToeBase", "ball_r"),
];

type Rotations = [Quat; JOINT_COUNT];

struct Clip {
    motion: MountedMotion,
    source_joints: HashMap<&'static str, usize>,
    reference: Vec<Mat4>,
    world: Vec<Mat4>,
    contact_phase: f64,
    travel: f32,
}

impl Clip {
    fn load(directory: &Path, name: &str, align_contact: bool) -> Option<Self> {
        let motion = load_cooked_clip(
            directory,
            &format!("{name}.fpclip"),
            &format!("{name}.fpclip.fp"),
        )?;
        let source_joints = JOINTS
            .iter()
            .map(|&(target, source)| {
                let index = motion
                    .joint_names
                    .iter()
                    .position(|n| n.eq_ignore_ascii_case(source))?;
                Some((target, index))
            })
            .collect::<Option<HashMap<_, _>>>()?;
        let mut reference = Vec::<Mat4>::with_capacity(motion.parents.len());
        for (&parent, joint) in motion.parents.iter().zip(&motion.rest.joints) {
            let local = Mat4::from_scale_rotation_translation(
                joint.scale,
                joint.rotation,
                joint.translation,
            );
            reference.push(if parent < 0 {
                local
            } else {
                reference[parent as usize] * local
            });
        }
        let mut clip = Self {
            world: vec![Mat4::IDENTITY; reference.len()],
            motion,
            source_joints,
            reference,
            contact_phase: 0.0,
            travel: 0.0,
        };
        if align_contact {
            let start = clip.motion.sample_local(0.0, false).ok()?.joints[0].translation;
            // Sample inside the endpoint because the cooked packet loops at duration.
            let end = clip
                .motion
                .sample_local(clip.motion.duration - 0.0001, false)
                .ok()?
                .joints[0]
                .translation;
            clip.travel = (end - start).length();
            if clip.travel < 0.1 {
                return None;
            }
            let left = clip.source_joints["LeftFoot"];
            let right = clip.source_joints["RightFoot"];
            let mut lead = f32::NEG_INFINITY;
            for frame in 0..32 {
                let phase = f64::from(frame) / 32.0;
                clip.motion
                    .sample_world(phase * clip.motion.duration, true, &mut clip.world)
                    .ok()?;
                let extension = clip.world[left].w_axis.x - clip.world[right].w_axis.x;
                if extension > lead {
                    lead = extension;
                    clip.contact_phase = phase;
                }
            }
        }
        Some(clip)
    }

    fn cycle(&mut self, skeleton: &FpaSkeleton, phase: f32) -> Option<Rotations> {
        let time = (f64::from(phase) + self.contact_phase).fract() * self.motion.duration;
        self.sample(skeleton, time, true)
    }

    fn strike_contact(&mut self) -> Option<f32> {
        let hands = [
            self.source_joints["RightHand"],
            self.source_joints["LeftHand"],
        ];
        let hip = self.source_joints["Hips"];
        let mut lead = f32::NEG_INFINITY;
        let mut contact = 0.5;
        // The mounted source faces +X. Find its maximum forward hand extension
        // so the rendered punch reaches contact on the same tick as the host.
        for frame in 4..29 {
            let phase = frame as f32 / 32.0;
            self.motion
                .sample_world(
                    f64::from(phase) * self.motion.duration,
                    true,
                    &mut self.world,
                )
                .ok()?;
            let reach = hands
                .map(|hand| self.world[hand].w_axis.x - self.world[hip].w_axis.x)
                .into_iter()
                .fold(f32::NEG_INFINITY, f32::max);
            if reach > lead {
                lead = reach;
                contact = phase;
            }
        }
        Some(contact)
    }

    fn one_shot(&mut self, skeleton: &FpaSkeleton, phase: f32) -> Option<Rotations> {
        self.sample(skeleton, f64::from(phase) * self.motion.duration, false)
    }

    fn sample(&mut self, skeleton: &FpaSkeleton, time: f64, looping: bool) -> Option<Rotations> {
        let duration = self.motion.duration;
        let time = if looping {
            time.rem_euclid(duration)
        } else {
            time.clamp(0.0, duration - 0.000001)
        };
        self.motion.sample_world(time, true, &mut self.world).ok()?;
        // The cooked Hyper skeleton faces +X. The donor faces +Z.
        let basis = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        let pivots: [Vec3; JOINT_COUNT] =
            std::array::from_fn(|i| skeleton.inv_binds[i].inverse().w_axis.truncate());
        let mut rotations = [Quat::IDENTITY; JOINT_COUNT];
        let mut alignment = [Quat::IDENTITY; JOINT_COUNT];
        for (i, name) in skeleton.names.iter().enumerate() {
            let parent = skeleton.parents[i];
            let Some(&source) = self.source_joints.get(name.as_str()) else {
                if parent >= 0 {
                    rotations[i] = rotations[parent as usize];
                }
                continue;
            };
            let tip = match name.as_str() {
                "LeftArm" => Some("LeftForeArm"),
                "RightArm" => Some("RightForeArm"),
                "LeftForeArm" => Some("LeftHand"),
                "RightForeArm" => Some("RightHand"),
                "LeftUpLeg" => Some("LeftLeg"),
                "RightUpLeg" => Some("RightLeg"),
                "LeftLeg" => Some("LeftFoot"),
                "RightLeg" => Some("RightFoot"),
                _ => None,
            };
            if let Some(tip) = tip {
                let target_tip = skeleton.names.iter().position(|name| name == tip)?;
                let source_tip = self.source_joints[tip];
                let target_dir = (pivots[target_tip] - pivots[i]).try_normalize()?;
                let source_dir = (self.reference[source_tip].w_axis
                    - self.reference[source].w_axis)
                    .truncate()
                    .try_normalize()?;
                // Match the reference segment before applying Hyper's animated delta.
                // The donor's T-pose arms start much wider than Hyper's A-pose.
                alignment[i] = Quat::from_rotation_arc(target_dir, basis * source_dir);
            } else if matches!(name.as_str(), "LeftHand" | "RightHand") {
                alignment[i] = alignment[parent as usize];
            }
            let (_, rest, _) = self.reference[source].to_scale_rotation_translation();
            let (_, animated, _) = self.world[source].to_scale_rotation_translation();
            let delta = basis * animated * rest.inverse() * basis.inverse();
            rotations[i] = (delta * alignment[i]).normalize();
        }
        Some(rotations)
    }
}

pub(super) struct HyperMotion {
    idle: Clip,
    walk: Clip,
    run: Clip,
    sprint: Clip,
    takeoff: Clip,
    fall: Clip,
    land: Clip,
    combat_strike: Option<Clip>,
    combat_contact: f32,
    combat_hit: Option<Clip>,
    combat_fall: Option<Clip>,
}

fn smooth(value: f32) -> f32 {
    let x = value.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn blend(a: Rotations, b: Rotations, weight: f32) -> Rotations {
    std::array::from_fn(|i| a[i].slerp(b[i], weight))
}

#[derive(Clone, Copy)]
pub(super) struct HyperStride([f32; 3]);

impl HyperStride {
    pub(super) fn distance_at(self, speed: f32) -> f32 {
        let (run_weight, sprint_weight) = speed_weights(speed);
        let [walk, run, sprint] = self.0;
        let jog = walk + (run - walk) * run_weight;
        jog + (sprint - jog) * sprint_weight
    }
}

fn speed_weights(speed: f32) -> (f32, f32) {
    (smooth((speed - 1.65) / 2.15), smooth((speed - 3.80) / 2.30))
}

impl HyperMotion {
    pub(super) fn load(dir: &Path) -> Option<Self> {
        let mut combat_strike = Clip::load(
            dir,
            "Anim_Fists_Light_Steel_Attack_Melee_B_NoRootMotion",
            false,
        );
        let combat_contact = combat_strike
            .as_mut()
            .and_then(Clip::strike_contact)
            .unwrap_or(0.5);
        Some(Self {
            idle: Clip::load(dir, "M_Relaxed_Stand_Idle_Loop", false)?,
            walk: Clip::load(dir, "M_Relaxed_Walk_Loop_F", true)?,
            run: Clip::load(dir, "M_Relaxed_Run_Loop_F", true)?,
            sprint: Clip::load(dir, "M_Relaxed_Sprint_Loop_F", true)?,
            takeoff: Clip::load(dir, "M_Relaxed_Jump_F_Start_Stand_Lfoot", false)?,
            fall: Clip::load(dir, "M_Relaxed_Jump_Loop_Fall", false)?,
            land: Clip::load(dir, "M_Relaxed_Jump_F_Land_Stand_Light_Lfoot", false)?,
            combat_strike,
            combat_contact,
            combat_hit: Clip::load(dir, "Anim_HitReact_FromFront_01", false),
            combat_fall: Clip::load(dir, "MM_Death_Right_01", false),
        })
    }

    pub(super) fn stride(&self) -> HyperStride {
        HyperStride([self.walk.travel, self.run.travel, self.sprint.travel])
    }

    pub(super) fn sample(&mut self, sk: &FpaSkeleton, motion: Motion) -> Option<(Rotations, bool)> {
        let locomotion = self.sample_locomotion(sk, motion)?;
        let action = motion.combat;
        if let Some(fall) = action.fall {
            let pose = self
                .combat_fall
                .as_mut()
                .and_then(|clip| clip.one_shot(sk, fall));
            return Some(match pose {
                Some(pose) => (blend(locomotion, pose, smooth(fall / 0.16)), true),
                None => (locomotion, false),
            });
        }
        if let Some(strike) = action.strike {
            let source_phase = if strike <= 0.5 {
                strike * (2.0 * self.combat_contact)
            } else {
                self.combat_contact + (strike - 0.5) * (2.0 * (1.0 - self.combat_contact))
            };
            let pose = self
                .combat_strike
                .as_mut()
                .and_then(|clip| clip.one_shot(sk, source_phase));
            return Some(match pose {
                Some(pose) => {
                    let weight = smooth(strike / 0.15) * (1.0 - smooth((strike - 0.78) / 0.22));
                    (blend(locomotion, pose, weight), true)
                }
                None => (locomotion, false),
            });
        }
        if let Some(hurt) = action.hurt {
            let pose = self
                .combat_hit
                .as_mut()
                .and_then(|clip| clip.one_shot(sk, hurt));
            return Some(match pose {
                Some(pose) => (blend(locomotion, pose, (PI * hurt).sin() * 0.85), true),
                None => (locomotion, false),
            });
        }
        Some((locomotion, false))
    }

    fn sample_locomotion(&mut self, sk: &FpaSkeleton, motion: Motion) -> Option<Rotations> {
        let moving = smooth((motion.speed - 0.08) / 1.45);
        let (running, sprinting) = speed_weights(motion.speed);
        let ground = if sprinting >= 1.0 {
            self.sprint.cycle(sk, motion.phase)?
        } else if sprinting > 0.0 {
            blend(
                self.run.cycle(sk, motion.phase)?,
                self.sprint.cycle(sk, motion.phase)?,
                sprinting,
            )
        } else if running > 0.0 {
            blend(
                self.walk.cycle(sk, motion.phase)?,
                self.run.cycle(sk, motion.phase)?,
                running,
            )
        } else if moving >= 1.0 {
            self.walk.cycle(sk, motion.phase)?
        } else if moving > 0.0 {
            blend(
                self.idle.sample(sk, f64::from(motion.time), true)?,
                self.walk.cycle(sk, motion.phase)?,
                moving,
            )
        } else {
            self.idle.sample(sk, f64::from(motion.time), true)?
        };
        let air_weight = smooth(motion.airborne);
        if air_weight <= 0.0001 && motion.recovery >= 1.0 {
            return Some(ground);
        }
        let air_time = f64::from(motion.air_time);
        // The authored sequence includes anticipation before 0.62 s and a long
        // tail. Sample its launch-to-apex window on the controller's jump.
        let rise_time = 0.62 + (air_time / 0.39).clamp(0.0, 1.0) * 0.58;
        let takeoff = self.takeoff.sample(sk, rise_time, false)?;
        let fall_time = (air_time - 0.28).max(0.0);
        let fall = self.fall.sample(sk, fall_time, true)?;
        let descent = smooth((0.75 - motion.rising) / 0.60) * smooth(motion.air_time / 0.11);
        let air = blend(takeoff, fall, descent);
        if motion.recovery >= 1.0 {
            return Some(blend(ground, air, air_weight));
        }
        // Use the contact and absorb portion of the landing instead of replaying the descent.
        let land_time = 0.56 + f64::from(motion.recovery) * 0.53;
        let land = self.land.sample(sk, land_time, false)?;
        let recovery = blend(air, land, smooth(motion.recovery / 0.25));
        Some(blend(ground, recovery, 1.0 - smooth(motion.recovery)))
    }
}
