// SPDX-License-Identifier: MPL-2.0
//! Reusable 24-joint Andreas locomotion sampled from the existing Oxide Hyper clips.

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_core::mounted_motion::MountedMotion;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

pub const MOTION_JOINTS: usize = 24;
pub type MotionRotations = [Quat; MOTION_JOINTS];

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

/// Target skeleton data needed by the rotation retargeter. Rainline's `Andreas`
/// builds this from the same GLB bones the procedural palette already uses.
#[derive(Debug)]
pub struct MotionRig {
    pub names: Vec<String>,
    pub parents: Vec<i32>,
    pub inv_binds: Vec<Mat4>,
}

impl MotionRig {
    pub fn validate(&self) -> Result<(), String> {
        if self.names.len() != MOTION_JOINTS
            || self.parents.len() != MOTION_JOINTS
            || self.inv_binds.len() != MOTION_JOINTS
            || self.parents.first() != Some(&-1)
        {
            return Err("Oxide motion requires the 24-joint Andreas skeleton".into());
        }
        if self
            .parents
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, p)| *p < 0 || *p as usize >= i)
            || self.inv_binds.iter().any(|matrix| !matrix.is_finite())
        {
            return Err("Oxide motion skeleton is not parent-first or finite".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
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
        let index = std::fs::read(directory.join(format!("{name}.fpclip"))).ok()?;
        let packet = std::fs::read(directory.join(format!("{name}.fpclip.fp")))
            .or_else(|_| std::fs::read(directory.join("native").join(format!("{name}.fpclip.fp"))))
            .ok()?;
        let motion = MountedMotion::from_cooked(&index, &packet, true).ok()?;
        let source_joints = JOINTS
            .iter()
            .map(|&(target, source)| {
                let index = motion
                    .joint_names
                    .iter()
                    .position(|name| name.eq_ignore_ascii_case(source))?;
                Some((target, index))
            })
            .collect::<Option<HashMap<_, _>>>()?;
        let mut reference = Vec::with_capacity(motion.parents.len());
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

    fn cycle(&mut self, skeleton: &MotionRig, phase: f32) -> Option<MotionRotations> {
        let time = (f64::from(phase) + self.contact_phase).fract() * self.motion.duration;
        self.sample(skeleton, time, true)
    }

    fn sample(
        &mut self,
        skeleton: &MotionRig,
        time: f64,
        looping: bool,
    ) -> Option<MotionRotations> {
        let duration = self.motion.duration;
        let time = if looping {
            time.rem_euclid(duration)
        } else {
            time.clamp(0.0, duration - 0.000001)
        };
        self.motion.sample_world(time, true, &mut self.world).ok()?;
        let basis = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        let pivots: [Vec3; MOTION_JOINTS] =
            std::array::from_fn(|i| skeleton.inv_binds[i].inverse().w_axis.truncate());
        let mut rotations = [Quat::IDENTITY; MOTION_JOINTS];
        let mut alignment = [Quat::IDENTITY; MOTION_JOINTS];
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

fn smooth(value: f32) -> f32 {
    let x = value.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn blend(a: MotionRotations, b: MotionRotations, weight: f32) -> MotionRotations {
    std::array::from_fn(|i| a[i].slerp(b[i], weight))
}

/// Idle/walk half of the Oxide `HyperMotion` bank, shared with the main player.
#[derive(Debug)]
pub struct CharacterHyperMotion {
    idle: Clip,
    walk: Clip,
}

impl CharacterHyperMotion {
    pub fn load(motion_directory: &Path) -> Option<Self> {
        Some(Self {
            idle: Clip::load(motion_directory, "M_Relaxed_Stand_Idle_Loop", false)?,
            walk: Clip::load(motion_directory, "M_Relaxed_Walk_Loop_F", true)?,
        })
    }

    /// Sample authored idle/walk motion. `phase` is in cycles and should be
    /// advanced by ground distance / `walk_travel_m`, not by a wall clock.
    pub fn sample(
        &mut self,
        skeleton: &MotionRig,
        speed_mps: f32,
        phase: f32,
        time_s: f32,
    ) -> Option<MotionRotations> {
        if !speed_mps.is_finite() || !phase.is_finite() || !time_s.is_finite() {
            return None;
        }
        let moving = smooth((speed_mps - 0.08) / 1.05);
        let walk = self.walk.cycle(skeleton, phase)?;
        if moving <= 0.0 {
            self.idle.sample(skeleton, f64::from(time_s), true)
        } else if moving >= 1.0 {
            Some(walk)
        } else {
            Some(blend(
                self.idle.sample(skeleton, f64::from(time_s), true)?,
                walk,
                moving,
            ))
        }
    }

    pub fn walk_travel_m(&self) -> f32 {
        self.walk.travel
    }
}

/// Resolve the already-mounted Hyper animation directory for both binaries.
pub fn find_oxide_motion_directory() -> Option<PathBuf> {
    if let Some(directory) = std::env::var_os("OXIDE_MOTION_DIR") {
        let directory = PathBuf::from(directory);
        if directory.join("M_Relaxed_Walk_Loop_F.fpclip").is_file() {
            return Some(directory);
        }
    }
    let archive = std::env::var_os("OXIDE_MST_ARCHIVE")
        .map(PathBuf::from)
        .into_iter()
        .chain([
            PathBuf::from("port_mounts/port-archives/hyper-mst"),
            PathBuf::from("../port_mounts/port-archives/hyper-mst"),
            PathBuf::from("../../port_mounts/port-archives/hyper-mst"),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/port-archives/hyper-mst"),
        ]);
    archive
        .map(|root| root.join("motion"))
        .find(|motion| motion.join("M_Relaxed_Walk_Loop_F.fpclip").is_file())
}
