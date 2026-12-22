// SPDX-License-Identifier: MPL-2.0
//! Biped retarget for KineFX skeletons (`foreplay-polyamour::kinefx_retarget`, register T16).
//!
//! Licensed under `MPL-2.0`. Clean-room: designed from the public Houdini manual pages for
//! Biped Retarget and Full Body IK (see `docs/design/polymour-overhaul/rea/biped-retarget.md`).
//! No SideFX code, text, scenes or third-party motion clips are used; tests build their own
//! skeletons and walk cycles.
//!
//! Pipeline ([`retarget_clip`]):
//!
//! 1. **Joint map.** Roles are inferred from joint names ([`infer_role`]) on both skeletons, then
//!    manual pairs override them. Required groups (spine, arms, legs) are checked; an incomplete
//!    map fails with [`RetargetError::IncompleteMapping`] naming every broken group, unless
//!    `allow_partial` is set (the broken groups are then listed in the report and left at rest).
//! 2. **Rest-pose matching.** Each mapped bone gets an alignment rotation that turns the target
//!    rest bone direction onto the source rest bone direction, so a T-pose source drives an
//!    A-pose target without the arms flying up.
//! 3. **Normalised root-relative mapping.** World rotations are copied as deltas from rest
//!    (`Δ = Q_src · Q_src_rest⁻¹`) and the hips displacement is scaled by the leg-length ratio
//!    (stride scaling), copied, or kept in place.
//! 4. **Foot contacts.** Contacts are detected on the source (height + speed thresholds); each
//!    contact interval locks the target foot at one position, with eased blend windows outside
//!    the interval.
//! 5. **Full-body correction.** Hips are lowered just enough for both locked feet to be
//!    reachable, then two-bone IK chains (legs, optionally arms with reach scaling) place the
//!    end joints while the foot/hand keeps its retargeted world orientation.
//! 6. **Bake.** The result is an [`RtClip`] keyed by the target's stable joint ids, plus a
//!    [`RetargetReport`] with contact intervals, slip p95 before/after locking, hips drop, knee
//!    range and a content digest.

use crate::geo_detail::GeoDetail;
use crate::kinefx::{KineJoint, geo_to_skeleton};
use bevy_math::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

// ---------------------------------------------------------------------------------------------
// Skeleton, pose and clip
// ---------------------------------------------------------------------------------------------

/// Stable joint id derived from the joint name (FNV-1a 32). Reordering joints keeps ids.
pub fn stable_joint_id(name: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in name.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// One joint of a retarget skeleton. Transforms are local to the parent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RtJoint {
    pub id: u32,
    pub name: String,
    /// Parent index (`-1` for the root). Parents always precede children.
    pub parent: i32,
    /// Rest translation in the parent's frame (the root: world position).
    pub rest_offset: [f32; 3],
    /// Rest rotation relative to the parent (xyzw).
    pub rest_rot: [f32; 4],
}

/// Skeleton used by the retargeter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RtSkeleton {
    pub joints: Vec<RtJoint>,
}

/// A single frame: root translation plus one local rotation per joint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RtPose {
    pub root: [f32; 3],
    pub rot: Vec<[f32; 4]>,
}

/// Baked animation clip keyed by stable joint ids.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RtClip {
    pub fps: f32,
    pub joint_ids: Vec<u32>,
    pub joint_names: Vec<String>,
    pub frames: Vec<RtPose>,
}

fn q(a: [f32; 4]) -> Quat {
    Quat::from_array(a)
}
fn v(a: [f32; 3]) -> Vec3 {
    Vec3::from_array(a)
}

impl RtSkeleton {
    /// Builds a skeleton from world rest positions with identity joint orientations.
    pub fn from_world_positions(joints: &[(&str, i32, Vec3)]) -> Result<Self, RetargetError> {
        let mut out = Vec::with_capacity(joints.len());
        for (i, (name, parent, p)) in joints.iter().enumerate() {
            let offset = if *parent >= 0 {
                let pi = *parent as usize;
                if pi >= i {
                    return Err(RetargetError::BadHierarchy(name.to_string()));
                }
                *p - joints[pi].2
            } else {
                *p
            };
            out.push(RtJoint {
                id: stable_joint_id(name),
                name: name.to_string(),
                parent: *parent,
                rest_offset: offset.to_array(),
                rest_rot: Quat::IDENTITY.to_array(),
            });
        }
        Ok(Self { joints: out })
    }

    /// Adapter from KineFX joints (world `rest_transform` matrices).
    pub fn from_kine_joints(joints: &[KineJoint]) -> Result<Self, RetargetError> {
        let world: Vec<Mat4> = joints
            .iter()
            .map(|j| Mat4::from_cols_array(&j.rest_transform))
            .collect();
        let mut out = Vec::with_capacity(joints.len());
        for (i, j) in joints.iter().enumerate() {
            let (_, r, t) = world[i].to_scale_rotation_translation();
            let (off, rot) = if j.parent >= 0 {
                let pi = j.parent as usize;
                if pi >= i {
                    return Err(RetargetError::BadHierarchy(j.name.clone()));
                }
                let (_, pr, pt) = world[pi].to_scale_rotation_translation();
                (pr.inverse() * (t - pt), (pr.inverse() * r).normalize())
            } else {
                (t, r.normalize())
            };
            out.push(RtJoint {
                id: stable_joint_id(&j.name),
                name: j.name.clone(),
                parent: j.parent,
                rest_offset: off.to_array(),
                rest_rot: rot.to_array(),
            });
        }
        Ok(Self { joints: out })
    }

    /// Adapter from a rig-as-geometry [`GeoDetail`] (see [`crate::kinefx`]).
    pub fn from_geo(geo: &GeoDetail) -> Result<Self, RetargetError> {
        let joints =
            geo_to_skeleton(geo).map_err(|e| RetargetError::BadHierarchy(e.to_string()))?;
        Self::from_kine_joints(&joints)
    }

    pub fn len(&self) -> usize {
        self.joints.len()
    }
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// The rest pose as an [`RtPose`].
    pub fn rest_pose(&self) -> RtPose {
        RtPose {
            root: self.joints.first().map_or([0.0; 3], |j| j.rest_offset),
            rot: self.joints.iter().map(|j| j.rest_rot).collect(),
        }
    }

    /// Forward kinematics: world positions and rotations.
    pub fn fk(&self, pose: &RtPose) -> (Vec<Vec3>, Vec<Quat>) {
        let n = self.joints.len();
        let mut wp = vec![Vec3::ZERO; n];
        let mut wr = vec![Quat::IDENTITY; n];
        for (i, j) in self.joints.iter().enumerate() {
            let lr = pose.rot.get(i).map_or(q(j.rest_rot), |r| q(*r));
            if j.parent < 0 {
                wp[i] = v(pose.root);
                wr[i] = lr;
            } else {
                let p = j.parent as usize;
                wp[i] = wp[p] + wr[p] * v(j.rest_offset);
                wr[i] = (wr[p] * lr).normalize();
            }
        }
        (wp, wr)
    }

    /// Bone length from `joint` to its parent.
    fn seg_len(&self, joint: usize) -> f32 {
        v(self.joints[joint].rest_offset).length()
    }
}

impl RtClip {
    /// Empty clip shaped for `skel`.
    pub fn for_skeleton(skel: &RtSkeleton, fps: f32) -> Self {
        Self {
            fps,
            joint_ids: skel.joints.iter().map(|j| j.id).collect(),
            joint_names: skel.joints.iter().map(|j| j.name.clone()).collect(),
            frames: Vec::new(),
        }
    }

    /// Content digest over ids, fps and every value (canonicalised `-0.0`).
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for b in bytes {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let f = |x: f32| if x == 0.0 { 0u32 } else { x.to_bits() };
        mix(&f(self.fps).to_le_bytes());
        for id in &self.joint_ids {
            mix(&id.to_le_bytes());
        }
        for fr in &self.frames {
            for x in fr.root {
                mix(&f(x).to_le_bytes());
            }
            for r in &fr.rot {
                for x in r {
                    mix(&f(*x).to_le_bytes());
                }
            }
        }
        h
    }
}

// ---------------------------------------------------------------------------------------------
// Roles and name inference
// ---------------------------------------------------------------------------------------------

/// Body side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Side::Left => "left",
            Side::Right => "right",
        }
    }
}

/// Semantic biped role of a joint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BipedRole {
    Hips,
    Spine,
    Chest,
    Neck,
    Head,
    Clavicle(Side),
    UpperArm(Side),
    Forearm(Side),
    Hand(Side),
    Thigh(Side),
    Shin(Side),
    Foot(Side),
    Toe(Side),
}

impl fmt::Display for BipedRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (side, part) = match self {
            BipedRole::Hips => (None, "hips"),
            BipedRole::Spine => (None, "spine"),
            BipedRole::Chest => (None, "chest"),
            BipedRole::Neck => (None, "neck"),
            BipedRole::Head => (None, "head"),
            BipedRole::Clavicle(s) => (Some(*s), "clavicle"),
            BipedRole::UpperArm(s) => (Some(*s), "upper_arm"),
            BipedRole::Forearm(s) => (Some(*s), "forearm"),
            BipedRole::Hand(s) => (Some(*s), "hand"),
            BipedRole::Thigh(s) => (Some(*s), "thigh"),
            BipedRole::Shin(s) => (Some(*s), "shin"),
            BipedRole::Foot(s) => (Some(*s), "foot"),
            BipedRole::Toe(s) => (Some(*s), "toe"),
        };
        match side {
            Some(s) => write!(f, "{}_{part}", s.name()),
            None => f.write_str(part),
        }
    }
}

impl BipedRole {
    /// The role whose joint the bone of this role points at.
    fn child(self) -> Option<BipedRole> {
        use BipedRole::*;
        Some(match self {
            Hips => Spine,
            Spine => Chest,
            Chest => Neck,
            Neck => Head,
            Clavicle(s) => UpperArm(s),
            UpperArm(s) => Forearm(s),
            Forearm(s) => Hand(s),
            Thigh(s) => Shin(s),
            Shin(s) => Foot(s),
            Foot(s) => Toe(s),
            Head | Hand(_) | Toe(_) => return None,
        })
    }
    fn parent(self) -> Option<BipedRole> {
        use BipedRole::*;
        Some(match self {
            Spine => Hips,
            Chest => Spine,
            Neck => Chest,
            Head => Neck,
            UpperArm(s) => Clavicle(s),
            Forearm(s) => UpperArm(s),
            Hand(s) => Forearm(s),
            Shin(s) => Thigh(s),
            Foot(s) => Shin(s),
            Toe(s) => Foot(s),
            Hips | Clavicle(_) | Thigh(_) => return None,
        })
    }
}

/// Required roles per named group; a group is broken when one is missing on either side.
fn required_groups() -> Vec<(&'static str, Vec<BipedRole>)> {
    use BipedRole::*;
    let arm = |s| vec![UpperArm(s), Forearm(s), Hand(s)];
    let leg = |s| vec![Thigh(s), Shin(s), Foot(s)];
    vec![
        ("spine", vec![Hips, Spine, Head]),
        ("left_arm", arm(Side::Left)),
        ("right_arm", arm(Side::Right)),
        ("left_leg", leg(Side::Left)),
        ("right_leg", leg(Side::Right)),
    ]
}

/// Infers a biped role from a joint name (case-insensitive; `Left`/`L_`/`_l` side markers;
/// common part words such as thigh/upleg/femur, shin/calf/knee/leg, forearm/lowerarm, ...).
pub fn infer_role(name: &str) -> Option<BipedRole> {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let left =
        s.starts_with("left") || s.starts_with("l_") || s.ends_with("_l") || s.contains("_left");
    let right =
        s.starts_with("right") || s.starts_with("r_") || s.ends_with("_r") || s.contains("_right");
    let side = match (left, right) {
        (true, false) => Some(Side::Left),
        (false, true) => Some(Side::Right),
        _ => None,
    };
    let mut core = s.replace("left", "").replace("right", "");
    if side.is_some() {
        for p in ["l_", "r_"] {
            if let Some(rest) = core.strip_prefix(p) {
                core = rest.to_string();
            }
        }
        for p in ["_l", "_r"] {
            if let Some(rest) = core.strip_suffix(p) {
                core = rest.to_string();
            }
        }
    }
    let core: String = core.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    let has = |words: &[&str]| words.iter().any(|w| core.contains(w));
    if let Some(sd) = side {
        use BipedRole::*;
        let r = if has(&["toe", "ball"]) {
            Toe(sd)
        } else if has(&["foot", "ankle"]) {
            Foot(sd)
        } else if has(&["forearm", "lowerarm", "elbow", "radius"]) {
            Forearm(sd)
        } else if has(&["upperarm", "humerus"]) || core == "arm" {
            UpperArm(sd)
        } else if has(&["hand", "wrist"]) {
            Hand(sd)
        } else if has(&["clavicle", "shoulder", "collar"]) {
            Clavicle(sd)
        } else if has(&["thigh", "upleg", "upperleg", "femur"]) {
            Thigh(sd)
        } else if has(&["shin", "calf", "lowerleg", "knee", "tibia"]) || core == "leg" {
            Shin(sd)
        } else {
            return None;
        };
        return Some(r);
    }
    if has(&["hips", "pelvis"]) {
        Some(BipedRole::Hips)
    } else if has(&["chest", "thorax"]) {
        Some(BipedRole::Chest)
    } else if has(&["spine"]) {
        Some(BipedRole::Spine)
    } else if has(&["neck"]) {
        Some(BipedRole::Neck)
    } else if core == "head" {
        Some(BipedRole::Head)
    } else {
        None
    }
}

/// Roles for every joint of `skel` (duplicates resolved: the first spine joint is `Spine`, the
/// last becomes `Chest` when there is no explicit chest; other duplicates keep the first).
pub fn infer_roles(skel: &RtSkeleton) -> Vec<Option<BipedRole>> {
    let mut roles: Vec<Option<BipedRole>> =
        skel.joints.iter().map(|j| infer_role(&j.name)).collect();
    let spines: Vec<usize> = (0..roles.len())
        .filter(|&i| roles[i] == Some(BipedRole::Spine))
        .collect();
    let has_chest = roles.contains(&Some(BipedRole::Chest));
    if !has_chest && spines.len() > 1 {
        roles[*spines.last().unwrap_or(&0)] = Some(BipedRole::Chest);
    }
    let mut seen = std::collections::BTreeSet::new();
    for r in roles.iter_mut() {
        if let Some(role) = *r
            && !seen.insert(role)
        {
            *r = None;
        }
    }
    roles
}

// ---------------------------------------------------------------------------------------------
// Spec, errors, report
// ---------------------------------------------------------------------------------------------

/// A manual `source -> target` joint pair (overrides name inference).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManualPair {
    pub source: String,
    pub target: String,
}

/// How joints are paired.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointMapSpec {
    /// Infer roles from names on both skeletons.
    pub auto: bool,
    pub manual: Vec<ManualPair>,
}

impl Default for JointMapSpec {
    fn default() -> Self {
        Self {
            auto: true,
            manual: Vec::new(),
        }
    }
}

/// What happens to the hips translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RootPolicy {
    /// Displacement scaled by the target/source leg-length ratio (horizontal part also by
    /// `stride_scale`).
    ScaleByLegLength,
    /// Displacement copied unchanged.
    Copy,
    /// Horizontal displacement removed (in-place loop), vertical scaled.
    InPlace,
}

/// Foot contact detection and locking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootContactSpec {
    pub enabled: bool,
    /// Max ankle height above the clip's lowest ankle (source units, metres).
    pub height_tol_m: f32,
    /// Max ankle speed (source units per second).
    pub speed_tol_mps: f32,
    /// Shorter intervals are ignored.
    pub min_frames: u32,
    /// Frames outside an interval over which the lock eases out.
    pub blend_frames: u32,
}

impl Default for FootContactSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            height_tol_m: 0.02,
            speed_tol_mps: 0.1,
            min_frames: 2,
            blend_frames: 3,
        }
    }
}

/// Full retarget recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetargetSpec {
    pub joint_map: JointMapSpec,
    /// Align target rest bone directions to the source rest bones (T-pose vs A-pose).
    pub match_rest_pose: bool,
    pub root: RootPolicy,
    pub stride_scale: f32,
    pub leg_ik: bool,
    pub arm_ik: bool,
    /// Hand targets: source shoulder→hand vector × arm-length ratio × `reach_scale`.
    pub reach_scale: f32,
    pub foot_contact: FootContactSpec,
    /// Lower the hips when a locked foot is out of reach.
    pub hips_correction: bool,
    /// Leave broken groups at rest instead of failing.
    pub allow_partial: bool,
}

impl Default for RetargetSpec {
    fn default() -> Self {
        Self {
            joint_map: JointMapSpec::default(),
            match_rest_pose: true,
            root: RootPolicy::ScaleByLegLength,
            stride_scale: 1.0,
            leg_ik: true,
            arm_ik: false,
            reach_scale: 1.0,
            foot_contact: FootContactSpec::default(),
            hips_correction: true,
            allow_partial: false,
        }
    }
}

/// A named group whose required roles are not mapped on one or both skeletons.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokenGroup {
    pub group: String,
    pub missing_in_source: Vec<String>,
    pub missing_in_target: Vec<String>,
}

impl fmt::Display for BrokenGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.group)?;
        if !self.missing_in_source.is_empty() {
            write!(f, " (source lacks {})", self.missing_in_source.join(", "))?;
        }
        if !self.missing_in_target.is_empty() {
            write!(f, " (target lacks {})", self.missing_in_target.join(", "))?;
        }
        Ok(())
    }
}

fn join_groups(groups: &[BrokenGroup]) -> String {
    groups
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// Retarget errors.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum RetargetError {
    #[error("joint '{0}' has a parent that does not precede it")]
    BadHierarchy(String),
    #[error("manual pair names unknown joint '{0}'")]
    UnknownJoint(String),
    #[error("clip has {clip} joints / ids that do not match the source skeleton ({skel})")]
    ClipMismatch { clip: usize, skel: usize },
    #[error("incomplete joint map, broken groups: {}", join_groups(.groups))]
    IncompleteMapping { groups: Vec<BrokenGroup> },
}

/// One detected contact interval (inclusive frames).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactInterval {
    pub side: Side,
    pub start: u32,
    pub end: u32,
}

/// What the retarget did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetargetReport {
    /// `(source joint, target joint)` names.
    pub mapped: Vec<(String, String)>,
    pub broken_groups: Vec<BrokenGroup>,
    pub leg_ratio: f32,
    pub contacts: Vec<ContactInterval>,
    /// Horizontal foot drift from the contact start, p95 over contact frames, before locking.
    pub slip_p95_naive_m: f32,
    /// Same after locking + IK.
    pub slip_p95_m: f32,
    pub max_hips_drop_m: f32,
    pub unreachable_frames: u32,
    pub knee_min_deg: f32,
    pub knee_max_deg: f32,
    /// Frames where a knee bent backwards (behind the hip–ankle line).
    pub knee_limit_violations: u32,
    pub digest: u64,
}

/// Baked result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetargetBake {
    pub clip: RtClip,
    pub report: RetargetReport,
}

// ---------------------------------------------------------------------------------------------
// Joint map
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct JointMap {
    /// target joint -> (source joint, role)
    by_target: Vec<Option<(usize, Option<BipedRole>)>>,
    src_role: std::collections::BTreeMap<BipedRole, usize>,
    tgt_role: std::collections::BTreeMap<BipedRole, usize>,
    broken: Vec<BrokenGroup>,
}

fn build_map(
    src: &RtSkeleton,
    tgt: &RtSkeleton,
    spec: &JointMapSpec,
) -> Result<JointMap, RetargetError> {
    let mut sr = if spec.auto {
        infer_roles(src)
    } else {
        vec![None; src.len()]
    };
    let mut tr = if spec.auto {
        infer_roles(tgt)
    } else {
        vec![None; tgt.len()]
    };
    let mut forced: Vec<(usize, usize)> = Vec::new();
    for pair in &spec.manual {
        let s = src
            .index_of(&pair.source)
            .ok_or_else(|| RetargetError::UnknownJoint(pair.source.clone()))?;
        let t = tgt
            .index_of(&pair.target)
            .ok_or_else(|| RetargetError::UnknownJoint(pair.target.clone()))?;
        // The pair wins over any inferred role on either side.
        let role = sr[s].or(tr[t]);
        if let Some(role) = role {
            for r in sr.iter_mut().chain(tr.iter_mut()) {
                if *r == Some(role) {
                    *r = None;
                }
            }
            sr[s] = Some(role);
        } else {
            sr[s] = None;
        }
        tr[t] = sr[s];
        forced.push((s, t));
    }
    let src_role: std::collections::BTreeMap<_, _> = sr
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.map(|r| (r, i)))
        .collect();
    let tgt_role: std::collections::BTreeMap<_, _> = tr
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.map(|r| (r, i)))
        .collect();
    let mut by_target = vec![None; tgt.len()];
    for (&role, &t) in &tgt_role {
        if let Some(&s) = src_role.get(&role) {
            by_target[t] = Some((s, Some(role)));
        }
    }
    for (s, t) in forced {
        if by_target[t].is_none() {
            by_target[t] = Some((s, None));
        }
    }
    let mut broken = Vec::new();
    for (group, roles) in required_groups() {
        let ms: Vec<String> = roles
            .iter()
            .filter(|r| !src_role.contains_key(r))
            .map(ToString::to_string)
            .collect();
        let mt: Vec<String> = roles
            .iter()
            .filter(|r| !tgt_role.contains_key(r))
            .map(ToString::to_string)
            .collect();
        if !ms.is_empty() || !mt.is_empty() {
            broken.push(BrokenGroup {
                group: group.to_string(),
                missing_in_source: ms,
                missing_in_target: mt,
            });
        }
    }
    Ok(JointMap {
        by_target,
        src_role,
        tgt_role,
        broken,
    })
}

impl JointMap {
    fn pair(&self, role: BipedRole) -> Option<(usize, usize)> {
        Some((*self.src_role.get(&role)?, *self.tgt_role.get(&role)?))
    }
    fn group_ok(&self, group: &str) -> bool {
        !self.broken.iter().any(|g| g.group == group)
    }
}

// ---------------------------------------------------------------------------------------------
// IK
// ---------------------------------------------------------------------------------------------

fn angle_between(a: Vec3, b: Vec3) -> f32 {
    let d = a.normalize_or_zero().dot(b.normalize_or_zero());
    d.clamp(-1.0, 1.0).acos()
}

/// Analytic two-bone IK in world space. Returns new world rotations of the upper and middle
/// joints. `pole` picks the bend plane when the chain is straight.
pub fn two_bone_ik(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    qa: Quat,
    qb: Quat,
    target: Vec3,
    pole: Vec3,
) -> (Quat, Quat) {
    let l1 = (b - a).length();
    let l2 = (c - b).length();
    if l1 < 1e-6 || l2 < 1e-6 {
        return (qa, qb);
    }
    let eps = 1e-4 * (l1 + l2);
    let d = (target - a)
        .length()
        .clamp((l1 - l2).abs() + eps, l1 + l2 - eps);
    let ac_ab_0 = angle_between(c - a, b - a);
    let ba_bc_0 = angle_between(a - b, c - b);
    let ac_ab_1 = ((l2 * l2 - l1 * l1 - d * d) / (-2.0 * l1 * d))
        .clamp(-1.0, 1.0)
        .acos();
    let ba_bc_1 = ((d * d - l1 * l1 - l2 * l2) / (-2.0 * l1 * l2))
        .clamp(-1.0, 1.0)
        .acos();
    let mut axis = (c - a).cross(b - a);
    if axis.length_squared() < 1e-10 * (l1 + l2).powi(4) {
        axis = (c - a).cross(pole);
    }
    if axis.length_squared() < 1e-12 {
        axis = (c - a).any_orthonormal_vector();
    }
    let axis = axis.normalize();
    let r0 = Quat::from_axis_angle(axis, ac_ab_1 - ac_ab_0);
    let r1 = Quat::from_axis_angle(axis, ba_bc_1 - ba_bc_0);
    let b1 = a + r0 * (b - a);
    let c1 = b1 + (r0 * r1) * (c - b);
    let from = (c1 - a).normalize_or_zero();
    let to = (target - a).normalize_or_zero();
    let r2 = if from == Vec3::ZERO || to == Vec3::ZERO {
        Quat::IDENTITY
    } else {
        Quat::from_rotation_arc(from, to)
    };
    ((r2 * r0 * qa).normalize(), (r2 * r0 * r1 * qb).normalize())
}

/// Sets world rotations of `a` (upper) and `b` (middle, child of `a`) and keeps `keep`'s world
/// rotation (child of `b`) by rewriting local rotations in `pose`.
#[allow(clippy::too_many_arguments)]
fn apply_chain_ik(
    skel: &RtSkeleton,
    pose: &mut RtPose,
    upper: usize,
    mid: usize,
    end: usize,
    target: Vec3,
    pole: Vec3,
) {
    let (wp, wr) = skel.fk(pose);
    let end_world = wr[end];
    let (na, nb) = two_bone_ik(
        wp[upper], wp[mid], wp[end], wr[upper], wr[mid], target, pole,
    );
    let pu = skel.joints[upper].parent;
    let parent_rot = if pu >= 0 {
        wr[pu as usize]
    } else {
        Quat::IDENTITY
    };
    pose.rot[upper] = (parent_rot.inverse() * na).normalize().to_array();
    // `mid` may sit under intermediate joints (e.g. twist joints) below `upper`.
    let mut tmp = pose.clone();
    tmp.rot[upper] = pose.rot[upper];
    let (_, wr2) = skel.fk(&tmp);
    let pm = skel.joints[mid].parent as usize;
    pose.rot[mid] = (wr2[pm].inverse() * nb).normalize().to_array();
    tmp.rot[mid] = pose.rot[mid];
    let (_, wr3) = skel.fk(&tmp);
    let pe = skel.joints[end].parent as usize;
    pose.rot[end] = (wr3[pe].inverse() * end_world).normalize().to_array();
}

// ---------------------------------------------------------------------------------------------
// Retarget
// ---------------------------------------------------------------------------------------------

fn leg_len(skel: &RtSkeleton, roles: &std::collections::BTreeMap<BipedRole, usize>) -> Option<f32> {
    let mut total = 0.0;
    let mut n = 0.0;
    for s in [Side::Left, Side::Right] {
        let (Some(&k), Some(&f)) = (
            roles.get(&BipedRole::Shin(s)),
            roles.get(&BipedRole::Foot(s)),
        ) else {
            continue;
        };
        total +=
            chain_len(skel, k, f) + chain_len_to_parent_role(skel, roles, BipedRole::Thigh(s), k);
        n += 1.0;
    }
    (n > 0.0).then(|| total / n)
}

/// Rest distance between joints `from` (ancestor) and `to` along the hierarchy as a straight line.
fn chain_len(skel: &RtSkeleton, from: usize, to: usize) -> f32 {
    let (wp, _) = skel.fk(&skel.rest_pose());
    (wp[to] - wp[from]).length()
}

fn chain_len_to_parent_role(
    skel: &RtSkeleton,
    roles: &std::collections::BTreeMap<BipedRole, usize>,
    role: BipedRole,
    child: usize,
) -> f32 {
    roles
        .get(&role)
        .map_or(skel.seg_len(child), |&a| chain_len(skel, a, child))
}

fn p95(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f32::total_cmp);
    let idx = ((values.len() as f32 - 1.0) * 0.95).round() as usize;
    values[idx.min(values.len() - 1)]
}

/// Horizontal drift of `joint` from its position at each interval start, p95 over all frames
/// of the given intervals.
pub fn foot_slip_p95(
    skel: &RtSkeleton,
    clip: &RtClip,
    joint: usize,
    intervals: &[(u32, u32)],
) -> f32 {
    let positions: Vec<Vec3> = clip.frames.iter().map(|f| skel.fk(f).0[joint]).collect();
    slip_from_positions(&positions, intervals)
}

fn slip_from_positions(positions: &[Vec3], intervals: &[(u32, u32)]) -> f32 {
    let mut slips = Vec::new();
    for &(a, b) in intervals {
        let Some(&p0) = positions.get(a as usize) else {
            continue;
        };
        for f in a..=b {
            if let Some(p) = positions.get(f as usize) {
                let d = *p - p0;
                slips.push((d.x * d.x + d.z * d.z).sqrt());
            }
        }
    }
    p95(&mut slips)
}

fn detect_contacts(
    positions: &[Vec3],
    ground: f32,
    fps: f32,
    spec: &FootContactSpec,
) -> Vec<(u32, u32)> {
    let n = positions.len();
    let mut flags = vec![false; n];
    for f in 0..n {
        let h = positions[f].y - ground;
        let speed = |a: usize, b: usize| {
            let d = positions[b] - positions[a];
            (d.x * d.x + d.z * d.z + d.y * d.y).sqrt() * fps
        };
        let back = if f > 0 {
            speed(f - 1, f)
        } else {
            f32::INFINITY
        };
        let fwd = if f + 1 < n {
            speed(f, f + 1)
        } else {
            f32::INFINITY
        };
        let sp = back.min(fwd);
        flags[f] = h <= spec.height_tol_m && sp <= spec.speed_tol_mps;
    }
    let mut out = Vec::new();
    let mut f = 0;
    while f < n {
        if flags[f] {
            let s = f;
            while f + 1 < n && flags[f + 1] {
                f += 1;
            }
            if (f - s + 1) as u32 >= spec.min_frames.max(1) {
                out.push((s as u32, f as u32));
            }
        }
        f += 1;
    }
    out
}

/// Retargets `clip` (animating `src`) onto `tgt` and bakes the result.
pub fn retarget_clip(
    src: &RtSkeleton,
    clip: &RtClip,
    tgt: &RtSkeleton,
    spec: &RetargetSpec,
) -> Result<RetargetBake, RetargetError> {
    for skel in [src, tgt] {
        for (i, j) in skel.joints.iter().enumerate() {
            if j.parent >= i as i32 || (i > 0 && j.parent < 0) && j.parent != -1 {
                return Err(RetargetError::BadHierarchy(j.name.clone()));
            }
        }
    }
    let ids_ok = clip.joint_ids.len() == src.len()
        && clip
            .joint_ids
            .iter()
            .zip(&src.joints)
            .all(|(a, j)| *a == j.id)
        && clip.frames.iter().all(|f| f.rot.len() == src.len());
    if !ids_ok {
        return Err(RetargetError::ClipMismatch {
            clip: clip.joint_ids.len(),
            skel: src.len(),
        });
    }
    let map = build_map(src, tgt, &spec.joint_map)?;
    if !map.broken.is_empty() && !spec.allow_partial {
        return Err(RetargetError::IncompleteMapping {
            groups: map.broken.clone(),
        });
    }

    let (sp, sq) = src.fk(&src.rest_pose());
    let (tp, tq) = tgt.fk(&tgt.rest_pose());

    // Rest alignment per target joint (rotate target rest bone onto source rest bone).
    let mut align = vec![Quat::IDENTITY; tgt.len()];
    if spec.match_rest_pose {
        let mut role_align: std::collections::BTreeMap<BipedRole, Quat> = Default::default();
        // Roles are processed parent-first so leaves can inherit.
        let mut ordered: Vec<(usize, BipedRole)> = map
            .by_target
            .iter()
            .enumerate()
            .filter_map(|(t, m)| m.and_then(|(_, r)| r).map(|r| (t, r)))
            .collect();
        ordered.sort_by_key(|x| x.0);
        for (t, role) in ordered {
            let s = map.src_role[&role];
            let child_pair = role.child().and_then(|c| map.pair(c)).or_else(|| {
                (role == BipedRole::Spine)
                    .then(|| map.pair(BipedRole::Neck))
                    .flatten()
            });
            let a = match child_pair {
                Some((cs, ct)) => {
                    let ds = (sp[cs] - sp[s]).normalize_or_zero();
                    let dt = (tp[ct] - tp[t]).normalize_or_zero();
                    if ds == Vec3::ZERO || dt == Vec3::ZERO {
                        Quat::IDENTITY
                    } else {
                        Quat::from_rotation_arc(dt, ds)
                    }
                }
                None => role
                    .parent()
                    .and_then(|p| role_align.get(&p).copied())
                    .unwrap_or(Quat::IDENTITY),
            };
            role_align.insert(role, a);
            align[t] = a;
        }
    }

    let src_leg = leg_len(src, &map.src_role);
    let tgt_leg = leg_len(tgt, &map.tgt_role);
    let hips = map.pair(BipedRole::Hips);
    let leg_ratio = match (src_leg, tgt_leg, hips) {
        (Some(a), Some(b), _) if a > 1e-6 => b / a,
        (_, _, Some((hs, ht))) if sp[hs].y.abs() > 1e-6 => tp[ht].y / sp[hs].y,
        _ => 1.0,
    };

    // ---- pass 1: naive rotation retarget + root mapping ----
    let mut out = RtClip::for_skeleton(tgt, clip.fps);
    let mut src_world = Vec::with_capacity(clip.frames.len());
    for frame in &clip.frames {
        let (swp, swr) = src.fk(frame);
        let mut pose = tgt.rest_pose();
        let mut wr = vec![Quat::IDENTITY; tgt.len()];
        for (t, joint) in tgt.joints.iter().enumerate() {
            let parent_w = if joint.parent >= 0 {
                wr[joint.parent as usize]
            } else {
                Quat::IDENTITY
            };
            let world = match map.by_target[t] {
                Some((s, role)) if role.is_none_or(|r| group_of_ok(&map, r)) => {
                    let delta = swr[s] * sq[s].inverse();
                    (delta * align[t] * tq[t]).normalize()
                }
                _ => (parent_w * q(joint.rest_rot)).normalize(),
            };
            wr[t] = world;
            pose.rot[t] = (parent_w.inverse() * world).normalize().to_array();
        }
        if let Some((hs, ht)) = hips {
            let d = swp[hs] - sp[hs];
            let dt = match spec.root {
                RootPolicy::ScaleByLegLength => {
                    let k = leg_ratio;
                    Vec3::new(
                        d.x * k * spec.stride_scale,
                        d.y * k,
                        d.z * k * spec.stride_scale,
                    )
                }
                RootPolicy::Copy => d,
                RootPolicy::InPlace => Vec3::new(0.0, d.y * leg_ratio, 0.0),
            };
            let desired = tp[ht] + dt;
            let (wp, _) = tgt.fk(&pose);
            let shift = desired - wp[ht];
            pose.root = (v(pose.root) + shift).to_array();
        }
        src_world.push(swp);
        out.frames.push(pose);
    }

    // ---- contacts on the source ----
    let mut contacts = Vec::new();
    let mut slip_naive = Vec::new();
    let mut slip_final_intervals: Vec<(usize, Vec<(u32, u32)>)> = Vec::new();
    let mut lock_targets: Vec<Vec<Option<(Vec3, f32)>>> = Vec::new(); // per side, per frame
    let mut leg_chains = Vec::new();
    let sides = [Side::Left, Side::Right];
    let feet_src: Vec<Option<usize>> = sides
        .iter()
        .map(|s| map.src_role.get(&BipedRole::Foot(*s)).copied())
        .collect();
    let ground = feet_src
        .iter()
        .flatten()
        .flat_map(|&f| src_world.iter().map(move |w| w[f].y))
        .fold(f32::INFINITY, f32::min);
    let naive_world: Vec<Vec<Vec3>> = out.frames.iter().map(|p| tgt.fk(p).0).collect();
    for (si, side) in sides.iter().enumerate() {
        let group = match side {
            Side::Left => "left_leg",
            Side::Right => "right_leg",
        };
        let (Some(fs), Some((thigh_t, shin_t, foot_t))) = (
            feet_src[si],
            map.tgt_role.get(&BipedRole::Thigh(*side)).and_then(|&a| {
                Some((
                    a,
                    *map.tgt_role.get(&BipedRole::Shin(*side))?,
                    *map.tgt_role.get(&BipedRole::Foot(*side))?,
                ))
            }),
        ) else {
            lock_targets.push(vec![None; out.frames.len()]);
            continue;
        };
        if !map.group_ok(group) {
            lock_targets.push(vec![None; out.frames.len()]);
            continue;
        }
        leg_chains.push((si, thigh_t, shin_t, foot_t));
        let src_pos: Vec<Vec3> = src_world.iter().map(|w| w[fs]).collect();
        let intervals = if spec.foot_contact.enabled {
            detect_contacts(&src_pos, ground, clip.fps, &spec.foot_contact)
        } else {
            Vec::new()
        };
        let tgt_pos: Vec<Vec3> = naive_world.iter().map(|w| w[foot_t]).collect();
        slip_naive.push(slip_from_positions(&tgt_pos, &intervals));
        let n = out.frames.len();
        let mut lt: Vec<Option<(Vec3, f32)>> = vec![None; n];
        let blend = spec.foot_contact.blend_frames as usize;
        for &(a, b) in &intervals {
            contacts.push(ContactInterval {
                side: *side,
                start: a,
                end: b,
            });
            let mid = ((a + b) / 2) as usize;
            let lock = tgt_pos[mid];
            for f in a as usize..=b as usize {
                lt[f] = Some((lock, 1.0));
            }
            for k in 1..=blend {
                let w = 1.0 - k as f32 / (blend as f32 + 1.0);
                for f in [(a as usize).checked_sub(k), Some(b as usize + k)]
                    .into_iter()
                    .flatten()
                {
                    if f < n && lt[f].is_none_or(|(_, ow)| ow < w) {
                        lt[f] = Some((lock, w));
                    }
                }
            }
        }
        slip_final_intervals.push((foot_t, intervals));
        lock_targets.push(lt);
    }

    // ---- pass 2: hips correction + limb IK ----
    let mut max_drop = 0.0f32;
    let mut unreachable = 0u32;
    if spec.leg_ik {
        for f in 0..out.frames.len() {
            let mut pose = out.frames[f].clone();
            let (wp, wr) = tgt.fk(&pose);
            let mut targets = Vec::new();
            for &(si, thigh, shin, foot) in &leg_chains {
                if let Some((lock, w)) = lock_targets[si][f] {
                    let naive = wp[foot];
                    targets.push((thigh, shin, foot, naive.lerp(lock, w)));
                }
            }
            if targets.is_empty() {
                continue;
            }
            if spec.hips_correction {
                let mut drop = 0.0f32;
                for &(thigh, shin, foot, t) in &targets {
                    let l = (tp[shin] - tp[thigh]).length() + (tp[foot] - tp[shin]).length();
                    let reach = 0.995 * l;
                    let h = wp[thigh] - t;
                    let horiz = h.x * h.x + h.z * h.z;
                    if h.length() > reach {
                        let rhs = reach * reach - horiz;
                        if rhs < 0.0 {
                            unreachable += 1;
                            drop = drop.max(h.y.max(0.0));
                        } else {
                            drop = drop.max(h.y - rhs.sqrt());
                        }
                    }
                }
                if drop > 0.0 {
                    max_drop = max_drop.max(drop);
                    pose.root[1] -= drop;
                }
            }
            for &(thigh, shin, foot, t) in &targets {
                let fwd = wr[hips.map_or(0, |h| h.1)] * Vec3::Z;
                apply_chain_ik(tgt, &mut pose, thigh, shin, foot, t, fwd);
            }
            out.frames[f] = pose;
        }
    }
    if spec.arm_ik {
        for side in sides {
            let group = match side {
                Side::Left => "left_arm",
                Side::Right => "right_arm",
            };
            let (Some((su, tu)), Some((sf, tf)), Some((sh, th))) = (
                map.pair(BipedRole::UpperArm(side)),
                map.pair(BipedRole::Forearm(side)),
                map.pair(BipedRole::Hand(side)),
            ) else {
                continue;
            };
            if !map.group_ok(group) {
                continue;
            }
            let sl = (sp[sf] - sp[su]).length() + (sp[sh] - sp[sf]).length();
            let tl = (tp[tf] - tp[tu]).length() + (tp[th] - tp[tf]).length();
            let ratio = if sl > 1e-6 { tl / sl } else { 1.0 };
            for f in 0..out.frames.len() {
                let mut pose = out.frames[f].clone();
                let (wp, wr) = tgt.fk(&pose);
                let sw = &src_world[f];
                let t = wp[tu] + (sw[sh] - sw[su]) * ratio * spec.reach_scale;
                let back = wr[hips.map_or(0, |h| h.1)] * Vec3::NEG_Z;
                apply_chain_ik(tgt, &mut pose, tu, tf, th, t, back);
                out.frames[f] = pose;
            }
        }
    }

    // ---- report ----
    let final_world: Vec<Vec<Vec3>> = out.frames.iter().map(|p| tgt.fk(p).0).collect();
    let mut slip_all = Vec::new();
    for (foot_t, intervals) in &slip_final_intervals {
        let pos: Vec<Vec3> = final_world.iter().map(|w| w[*foot_t]).collect();
        for &(a, b) in intervals {
            let p0 = pos[a as usize];
            for p in &pos[a as usize..=b as usize] {
                let d = *p - p0;
                slip_all.push((d.x * d.x + d.z * d.z).sqrt());
            }
        }
    }
    let (mut kmin, mut kmax, mut viol) = (180.0f32, 0.0f32, 0u32);
    for (fi, w) in final_world.iter().enumerate() {
        let (_, wr) = tgt.fk(&out.frames[fi]);
        let fwd = wr[hips.map_or(0, |h| h.1)] * Vec3::Z;
        for &(_, thigh, shin, foot) in &leg_chains {
            let ang = angle_between(w[thigh] - w[shin], w[foot] - w[shin]).to_degrees();
            kmin = kmin.min(ang);
            kmax = kmax.max(ang);
            let line = (w[foot] - w[thigh]).normalize_or_zero();
            let off = (w[shin] - w[thigh]) - line * (w[shin] - w[thigh]).dot(line);
            if off.dot(fwd) < -1e-3 {
                viol += 1;
            }
        }
    }
    let mapped = map
        .by_target
        .iter()
        .enumerate()
        .filter_map(|(t, m)| {
            m.map(|(s, _)| (src.joints[s].name.clone(), tgt.joints[t].name.clone()))
        })
        .collect();
    let digest = out.digest();
    Ok(RetargetBake {
        report: RetargetReport {
            mapped,
            broken_groups: map.broken.clone(),
            leg_ratio,
            contacts,
            slip_p95_naive_m: p95(&mut slip_naive.clone())
                .max(slip_naive.iter().copied().fold(0.0, f32::max)),
            slip_p95_m: p95(&mut slip_all),
            max_hips_drop_m: max_drop,
            unreachable_frames: unreachable,
            knee_min_deg: kmin,
            knee_max_deg: kmax,
            knee_limit_violations: viol,
            digest,
        },
        clip: out,
    })
}

fn group_of_ok(map: &JointMap, role: BipedRole) -> bool {
    use BipedRole::*;
    let g = match role {
        Hips | Spine | Chest | Neck | Head => "spine",
        Clavicle(Side::Left) | UpperArm(Side::Left) | Forearm(Side::Left) | Hand(Side::Left) => {
            "left_arm"
        }
        Clavicle(Side::Right)
        | UpperArm(Side::Right)
        | Forearm(Side::Right)
        | Hand(Side::Right) => "right_arm",
        Thigh(Side::Left) | Shin(Side::Left) | Foot(Side::Left) | Toe(Side::Left) => "left_leg",
        _ => "right_leg",
    };
    map.group_ok(g)
}

// ---------------------------------------------------------------------------------------------
// Synthetic bipeds and walk (test fixtures, also useful as editor demo content)
// ---------------------------------------------------------------------------------------------

/// Joint naming convention for synthetic bipeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BipedNaming {
    /// `Hips`, `LeftThigh`, `LeftShin`, ...
    Pascal,
    /// `pelvis`, `thigh_l`, `calf_l`, ...
    Snake,
}

/// Proportions of a synthetic biped (metres). Y up, +Z forward, character left = +X.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BipedProportions {
    pub ankle_height: f32,
    pub shin: f32,
    pub thigh: f32,
    pub hip_half_width: f32,
    pub spine: f32,
    pub chest: f32,
    pub neck: f32,
    pub shoulder_half_width: f32,
    pub upper_arm: f32,
    pub forearm: f32,
    pub hand: f32,
    pub foot_length: f32,
    /// Arm angle below horizontal in the rest pose (0 = T-pose, ~45 = A-pose).
    pub arm_down_deg: f32,
}

impl Default for BipedProportions {
    fn default() -> Self {
        Self {
            ankle_height: 0.08,
            shin: 0.42,
            thigh: 0.44,
            hip_half_width: 0.09,
            spine: 0.2,
            chest: 0.22,
            neck: 0.1,
            shoulder_half_width: 0.18,
            upper_arm: 0.28,
            forearm: 0.25,
            hand: 0.08,
            foot_length: 0.15,
            arm_down_deg: 0.0,
        }
    }
}

/// Builds a synthetic biped skeleton.
pub fn synthetic_biped(p: &BipedProportions, naming: BipedNaming) -> RtSkeleton {
    let names: [&str; 23] = match naming {
        BipedNaming::Pascal => [
            "Hips",
            "Spine",
            "Chest",
            "Neck",
            "Head",
            "LeftShoulder",
            "LeftUpperArm",
            "LeftForearm",
            "LeftHand",
            "RightShoulder",
            "RightUpperArm",
            "RightForearm",
            "RightHand",
            "LeftThigh",
            "LeftShin",
            "LeftFoot",
            "LeftToe",
            "RightThigh",
            "RightShin",
            "RightFoot",
            "RightToe",
            "",
            "",
        ],
        BipedNaming::Snake => [
            "pelvis",
            "spine_01",
            "spine_02",
            "neck_01",
            "head",
            "clavicle_l",
            "upperarm_l",
            "lowerarm_l",
            "hand_l",
            "clavicle_r",
            "upperarm_r",
            "lowerarm_r",
            "hand_r",
            "thigh_l",
            "calf_l",
            "foot_l",
            "ball_l",
            "thigh_r",
            "calf_r",
            "foot_r",
            "ball_r",
            "",
            "",
        ],
    };
    let knee_fwd = 0.012;
    let hip_y = p.ankle_height
        + (p.shin * p.shin - knee_fwd * knee_fwd).sqrt()
        + (p.thigh * p.thigh - knee_fwd * knee_fwd).sqrt();
    let pelvis = Vec3::new(0.0, hip_y + 0.06, 0.0);
    let spine = pelvis + Vec3::Y * 0.08;
    let chest = spine + Vec3::Y * p.spine;
    let neck = chest + Vec3::Y * p.chest;
    let head = neck + Vec3::Y * p.neck;
    let a = p.arm_down_deg.to_radians();
    let mut j: Vec<(&str, i32, Vec3)> = vec![
        (names[0], -1, pelvis),
        (names[1], 0, spine),
        (names[2], 1, chest),
        (names[3], 2, neck),
        (names[4], 3, head),
    ];
    for (k, s) in [1.0f32, -1.0].iter().enumerate() {
        let base = 5 + 4 * k;
        let clav = neck + Vec3::new(s * 0.04, -0.03, 0.0);
        let shoulder = Vec3::new(s * p.shoulder_half_width, clav.y, 0.0);
        let dir = Vec3::new(s * a.cos(), -a.sin(), 0.0);
        let elbow = shoulder + dir * p.upper_arm;
        let wrist = elbow + dir * p.forearm;
        j.push((names[base], 2, clav));
        j.push((names[base + 1], base as i32, shoulder));
        j.push((names[base + 2], base as i32 + 1, elbow));
        j.push((names[base + 3], base as i32 + 2, wrist));
        let _ = p.hand;
    }
    for (k, s) in [1.0f32, -1.0].iter().enumerate() {
        let base = 13 + 4 * k;
        let hip = Vec3::new(s * p.hip_half_width, hip_y, 0.0);
        let knee = Vec3::new(
            s * p.hip_half_width,
            hip_y - (p.thigh * p.thigh - knee_fwd * knee_fwd).sqrt(),
            knee_fwd,
        );
        let ankle = Vec3::new(s * p.hip_half_width, p.ankle_height, 0.0);
        let toe = ankle + Vec3::new(0.0, -p.ankle_height * 0.6, p.foot_length);
        j.push((names[base], 0, hip));
        j.push((names[base + 1], base as i32, knee));
        j.push((names[base + 2], base as i32 + 1, ankle));
        j.push((names[base + 3], base as i32 + 2, toe));
    }
    RtSkeleton::from_world_positions(&j).unwrap_or_default()
}

/// Walk-cycle parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkParams {
    pub fps: f32,
    pub cycles: f32,
    pub cycle_s: f32,
    /// Distance travelled per cycle (one left + one right step).
    pub stride_m: f32,
    pub lift_m: f32,
    /// Fraction of the cycle a foot is planted.
    pub stance: f32,
}

impl Default for WalkParams {
    fn default() -> Self {
        Self {
            fps: 30.0,
            cycles: 3.0,
            cycle_s: 1.0,
            stride_m: 0.9,
            lift_m: 0.1,
            stance: 0.6,
        }
    }
}

/// Generates a planted-foot walk on `skel` (roles inferred from names). Returns the clip and
/// the ground-truth stance intervals per side (`[left, right]`).
pub fn synthetic_walk(skel: &RtSkeleton, w: &WalkParams) -> (RtClip, [Vec<(u32, u32)>; 2]) {
    let roles: std::collections::BTreeMap<BipedRole, usize> = infer_roles(skel)
        .into_iter()
        .enumerate()
        .filter_map(|(i, r)| r.map(|r| (r, i)))
        .collect();
    let get = |r: BipedRole| roles.get(&r).copied().unwrap_or(0);
    let (rp, _) = skel.fk(&skel.rest_pose());
    let hips = get(BipedRole::Hips);
    let leg = |s: Side| {
        let (a, b, c) = (
            get(BipedRole::Thigh(s)),
            get(BipedRole::Shin(s)),
            get(BipedRole::Foot(s)),
        );
        ((rp[b] - rp[a]).length() + (rp[c] - rp[b]).length(), a, b, c)
    };
    let (l, ..) = leg(Side::Left);
    let rest_dv = rp[get(BipedRole::Thigh(Side::Left))].y - rp[get(BipedRole::Foot(Side::Left))].y;
    let half = w.stance * 0.5 * w.stride_m + 0.02;
    let dv = ((0.97 * l).powi(2) - half * half)
        .max(0.0)
        .sqrt()
        .min(rest_dv);
    let drop = rest_dv - dv;
    let v = w.stride_m / w.cycle_s;
    let n = (w.cycles * w.cycle_s * w.fps).round() as usize;
    let mut clip = RtClip::for_skeleton(skel, w.fps);
    let mut stance: [Vec<bool>; 2] = [vec![false; n], vec![false; n]];
    let tau = std::f32::consts::TAU;
    for f in 0..n {
        let t = f as f32 / w.fps;
        let ph = t / w.cycle_s;
        let mut pose = skel.rest_pose();
        let bob = 0.012 * (2.0 * tau * ph).cos();
        pose.root = (rp[hips] + Vec3::new(0.0, -drop + bob - 0.012, v * t)).to_array();
        let yaw = 0.07 * (tau * ph).sin();
        pose.rot[hips] = (Quat::from_rotation_y(yaw)
            * Quat::from_rotation_z(0.03 * (tau * ph).sin()))
        .to_array();
        pose.rot[get(BipedRole::Spine)] = Quat::from_rotation_y(-0.8 * yaw).to_array();
        for (k, s) in [Side::Left, Side::Right].into_iter().enumerate() {
            let o = if k == 0 { 0.0 } else { 0.5 };
            let swing = 0.35 * (tau * (ph + o)).cos();
            pose.rot[get(BipedRole::UpperArm(s))] = Quat::from_rotation_x(swing).to_array();
            pose.rot[get(BipedRole::Forearm(s))] =
                Quat::from_rotation_x(-0.3 - 0.15 * (tau * (ph + o)).sin()).to_array();
        }
        // Legs: analytic foot paths, solved with IK.
        for (k, s) in [Side::Left, Side::Right].into_iter().enumerate() {
            let o = if k == 0 { 0.0 } else { 0.5 };
            let u = ph + o;
            let cyc = u.floor();
            let phi = u - cyc;
            let z_k = v * w.cycle_s * (cyc + w.stance * 0.5 - o);
            let (_, thigh, shin, foot) = leg(s);
            let base = rp[foot];
            let (z, y, pitch) = if phi < w.stance {
                stance[k][f] = true;
                (z_k, base.y, 0.0)
            } else {
                let sw = (phi - w.stance) / (1.0 - w.stance);
                let e = sw * sw * (3.0 - 2.0 * sw);
                (
                    z_k + v * w.cycle_s * e,
                    base.y + w.lift_m * (std::f32::consts::PI * sw).sin(),
                    -0.3 * (std::f32::consts::PI * sw).sin(),
                )
            };
            let target = Vec3::new(base.x, y, z);
            // Foot keeps a world orientation (flat when planted).
            let (_, wr) = skel.fk(&pose);
            let fwd = wr[hips] * Vec3::Z;
            let (wp0, _) = skel.fk(&pose);
            let _ = wp0;
            let mut p2 = pose.clone();
            let shin_parent = skel.joints[foot].parent as usize;
            // Make the desired foot world rotation explicit before IK.
            let (_, wr_now) = skel.fk(&p2);
            let desired_foot = Quat::from_rotation_y(0.0) * Quat::from_rotation_x(pitch);
            p2.rot[foot] = (wr_now[shin_parent].inverse() * desired_foot).to_array();
            apply_chain_ik(skel, &mut p2, thigh, shin, foot, target, fwd);
            pose = p2;
        }
        clip.frames.push(pose);
    }
    let intervals = |flags: &Vec<bool>| {
        let mut out = Vec::new();
        let mut f = 0;
        while f < flags.len() {
            if flags[f] {
                let s = f;
                while f + 1 < flags.len() && flags[f + 1] {
                    f += 1;
                }
                out.push((s as u32, f as u32));
            }
            f += 1;
        }
        out
    };
    let gt = [intervals(&stance[0]), intervals(&stance[1])];
    (clip, gt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tall_target() -> RtSkeleton {
        let p = BipedProportions {
            ankle_height: 0.09,
            shin: 0.46,
            thigh: 0.56,
            hip_half_width: 0.11,
            spine: 0.17,
            chest: 0.2,
            upper_arm: 0.33,
            forearm: 0.27,
            arm_down_deg: 45.0,
            ..Default::default()
        };
        synthetic_biped(&p, BipedNaming::Snake)
    }

    #[test]
    fn role_inference_covers_common_conventions() {
        use BipedRole::*;
        assert_eq!(infer_role("LeftUpLeg"), Some(Thigh(Side::Left)));
        assert_eq!(infer_role("LeftLeg"), Some(Shin(Side::Left)));
        assert_eq!(infer_role("calf_r"), Some(Shin(Side::Right)));
        assert_eq!(infer_role("L_Forearm"), Some(Forearm(Side::Left)));
        assert_eq!(infer_role("lowerarm_l"), Some(Forearm(Side::Left)));
        assert_eq!(infer_role("RightArm"), Some(UpperArm(Side::Right)));
        assert_eq!(infer_role("ball_l"), Some(Toe(Side::Left)));
        assert_eq!(infer_role("pelvis"), Some(Hips));
        assert_eq!(infer_role("head"), Some(Head));
        assert_eq!(infer_role("prop_sword"), None);
        let roles = infer_roles(&tall_target());
        assert_eq!(roles[1], Some(Spine));
        assert_eq!(roles[2], Some(Chest));
    }

    #[test]
    fn two_bone_ik_reaches_and_bends_forward() {
        let a = Vec3::new(0.0, 1.0, 0.0);
        let b = Vec3::new(0.0, 0.5, 0.0);
        let c = Vec3::ZERO;
        let t = Vec3::new(0.0, 0.2, 0.2);
        let (qa, qb) = two_bone_ik(a, b, c, Quat::IDENTITY, Quat::IDENTITY, t, Vec3::Z);
        let b1 = a + qa * (b - a);
        let c1 = b1 + qb * (c - b);
        assert!((c1 - t).length() < 1e-4, "{c1:?}");
        assert!(b1.z > 0.0, "knee must bend toward the pole");
    }

    #[test]
    fn retarget_walk_between_different_bipeds_locks_feet() {
        let src = synthetic_biped(&BipedProportions::default(), BipedNaming::Pascal);
        let (clip, gt) = synthetic_walk(&src, &WalkParams::default());
        // The source itself is planted.
        let lf = src.index_of("LeftFoot").unwrap();
        assert!(foot_slip_p95(&src, &clip, lf, &gt[0]) < 1e-3);

        let tgt = tall_target();
        let bake = retarget_clip(&src, &clip, &tgt, &RetargetSpec::default()).unwrap();
        let r = &bake.report;
        assert!(r.broken_groups.is_empty());
        assert!(r.contacts.len() >= 4, "{:?}", r.contacts);
        // Ground-truth stance frames on the target.
        let mut worst = 0.0f32;
        for (k, name) in ["foot_l", "foot_r"].iter().enumerate() {
            let j = tgt.index_of(name).unwrap();
            worst = worst.max(foot_slip_p95(&tgt, &bake.clip, j, &gt[k]));
        }
        eprintln!(
            "retarget: gt slip p95 {worst:.5} m, report naive {:.4} locked {:.5}, hips drop {:.4}, knee {:.1}..{:.1}",
            r.slip_p95_naive_m, r.slip_p95_m, r.max_hips_drop_m, r.knee_min_deg, r.knee_max_deg
        );
        assert!(worst < 0.02, "slip p95 {worst}");
        assert!(r.slip_p95_m < 0.02);
        assert!(
            r.slip_p95_naive_m > r.slip_p95_m,
            "naive {} vs locked {}",
            r.slip_p95_naive_m,
            r.slip_p95_m
        );
        assert_eq!(r.knee_limit_violations, 0);
        assert!(r.knee_min_deg > 20.0, "{}", r.knee_min_deg);
        // Stable ids and determinism.
        assert_eq!(
            bake.clip.joint_ids,
            tgt.joints.iter().map(|j| j.id).collect::<Vec<_>>()
        );
        let again = retarget_clip(&src, &clip, &tgt, &RetargetSpec::default()).unwrap();
        assert_eq!(again.report.digest, r.digest);
        // Bake -> serialise -> reopen keeps the digest.
        let json = serde_json::to_string(&bake).unwrap();
        let back: RetargetBake = serde_json::from_str(&json).unwrap();
        assert_eq!(back.clip.digest(), r.digest);
        // A-pose target arms: rest matching keeps the upper arm at the source direction.
        let f0 = &bake.clip.frames[0];
        let (wp, _) = tgt.fk(f0);
        let (swp, _) = src.fk(&clip.frames[0]);
        let ua = tgt.index_of("upperarm_l").unwrap();
        let fa = tgt.index_of("lowerarm_l").unwrap();
        let dir_t = (wp[fa] - wp[ua]).normalize();
        let dir_s = (swp[src.index_of("LeftForearm").unwrap()]
            - swp[src.index_of("LeftUpperArm").unwrap()])
        .normalize();
        assert!(dir_t.dot(dir_s) > 0.999, "{dir_t:?} vs {dir_s:?}");
    }

    #[test]
    fn incomplete_map_names_broken_group_and_manual_pair_fixes_it() {
        let src = synthetic_biped(&BipedProportions::default(), BipedNaming::Pascal);
        let (clip, _) = synthetic_walk(
            &src,
            &WalkParams {
                cycles: 1.0,
                ..Default::default()
            },
        );
        let mut tgt = tall_target();
        let k = tgt.index_of("calf_l").unwrap();
        tgt.joints[k].name = "knee_bone_lft".into();
        tgt.joints[k].id = stable_joint_id("knee_bone_lft");
        let err = retarget_clip(&src, &clip, &tgt, &RetargetSpec::default()).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("left_leg") && msg.contains("left_shin"),
            "{msg}"
        );
        assert!(!msg.contains("right_leg"));

        let partial = RetargetSpec {
            allow_partial: true,
            ..Default::default()
        };
        let b = retarget_clip(&src, &clip, &tgt, &partial).unwrap();
        assert_eq!(b.report.broken_groups.len(), 1);

        let mut spec = RetargetSpec::default();
        spec.joint_map.manual.push(ManualPair {
            source: "LeftShin".into(),
            target: "knee_bone_lft".into(),
        });
        let b = retarget_clip(&src, &clip, &tgt, &spec).unwrap();
        assert!(b.report.broken_groups.is_empty());
        assert!(b.report.slip_p95_m < 0.02);
    }

    #[test]
    fn kinefx_geo_adapter_round_trips() {
        let joints = vec![
            KineJoint::new("Hips", -1, Vec3::new(0.0, 1.0, 0.0), 0.1),
            KineJoint::new("Spine", 0, Vec3::new(0.0, 1.2, 0.0), 0.1),
        ];
        let geo = crate::kinefx::skeleton_to_geo(&joints);
        let s = RtSkeleton::from_geo(&geo).unwrap();
        let (wp, _) = s.fk(&s.rest_pose());
        assert!((wp[1] - Vec3::new(0.0, 1.2, 0.0)).length() < 1e-5);
        assert_eq!(s.joints[1].id, stable_joint_id("Spine"));
    }
}
