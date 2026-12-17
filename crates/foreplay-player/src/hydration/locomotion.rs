// SPDX-License-Identifier: MPL-2.0
//! In-place locomotion for the standard mannequin stage. The AnimationTree
//! drives its connected actors, each with its own gait and bind proportions.
//! All transforms are sampled from procedural clips, without loading GLBs.
use super::{
    FIXED_DT_120HZ, fnv1a_f32, fnv1a_quat, fnv1a_u64, fnv1a_vec3, has_group, prop_bool, prop_f32,
    prop_quat, prop_str, prop_string_array, prop_vec3,
};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_assets::mannequins::{
    BindStance, CanonicalBone as Bone, OwnSkinRetargeter, RetargetedPose, RigDialect,
    RigSkeletonBind, StandardCharacterId, build_procedural_bind_skeleton_with_stance,
};
use foreplay_core::locomotion_crafter::{
    AuthoredTrsClip, BoneFeatherMask, BonePoseInertializer, FootPhaseSyncGroup, FootSyncEventKind,
    GaitArchetype, GaitStyleKnobs, HumanoidPoseTrs, HumanoidRigMap, JointTrs,
    LocomotionClipCrafter, OrientationWarper, StrideWarper, blend_layered_per_bone,
};
use foreplay_ir::{IrNode, IrScene, NodeId};

// Same coordinates and order as the editor's locomotion canvas.
const POINTS: [(&str, f32, f32); 7] = [
    ("Idle", 0., 0.),
    ("WalkFwd", 0., 0.5),
    ("WalkBwd", 0., -0.75),
    ("StrafeL", -0.85, 0.),
    ("StrafeR", 0.85, 0.),
    ("JogFwd", 0., 1.),
    ("SprintFwd", 0., 1.45),
];
const DIALECTS: [RigDialect; 5] = [
    RigDialect::Ue5Mannequin,
    RigDialect::Mixamo,
    RigDialect::Anima44,
    RigDialect::MhxDaz,
    RigDialect::RigifyDef,
];

fn dialect(name: &str) -> Option<RigDialect> {
    match name {
        "UE5-25" | "ue5_25" => Some(RigDialect::Ue5Mannequin),
        "Mixamo-54" | "mixamo_54" => Some(RigDialect::Mixamo),
        "Anima-44" | "anima_44" => Some(RigDialect::Anima44),
        "MHX-Daz" | "mhx_daz" => Some(RigDialect::MhxDaz),
        "Rigify-DEF" | "rigify_def" => Some(RigDialect::RigifyDef),
        _ => None,
    }
}

fn knob(scene: &IrScene, key: &str, fallback: f32) -> f32 {
    scene
        .feel_overrides
        .get(key)
        .map(|v| *v as f32)
        .filter(|v| v.is_finite())
        .unwrap_or(fallback)
}

fn switch(scene: &IrScene, node: &IrNode, key: &str) -> bool {
    let fallback = prop_bool(node, key).unwrap_or(true);
    knob(scene, &format!("loco.{key}"), u8::from(fallback) as f32) >= 0.5
}

#[derive(Clone, Debug)]
pub struct Mannequin {
    pub id: NodeId,
    pub source: RigSkeletonBind,
    pub target: RigSkeletonBind,
    /// Local source pose, including stride and orientation corrections.
    pub pose: HumanoidPoseTrs,
    pub retargeted: RetargetedPose,
    /// Target joint positions in the scene, in target skeleton order.
    pub positions: Vec<Vec3>,
    pub stride_scale: f32,
    transform: JointTrs,
    rig: HumanoidRigMap,
    mask: BoneFeatherMask,
    clips: [AuthoredTrsClip; 3],
    inertial: BonePoseInertializer,
    retarget: OwnSkinRetargeter,
    scale_hips: bool,
    pelvis: usize,
}

impl Mannequin {
    fn from_node(scene: &IrScene, node: &IrNode, hub: &IrNode) -> Option<Self> {
        let player = has_group(node, "players");
        let mut id = match prop_str(node, "mannequin_preset")? {
            "andreas_xirtus" => StandardCharacterId::AndreasXirtus,
            "andreas_graphene" => StandardCharacterId::AndreasXirtusGraphene,
            "suprasurfer_blonde_hipster" => StandardCharacterId::BlondeHipsterFemale,
            "ian_crossland" => StandardCharacterId::IanCrossland,
            "white_woman_mhx" => StandardCharacterId::RosebudFemaleMhx,
            _ => return None,
        };
        let mut src_dialect =
            dialect(prop_str(node, "rig_dialect").or_else(|| prop_str(hub, "source_dialect"))?)?;
        if player {
            // Studio selection knobs apply only to the player, never flatten
            // the companion's distinct preset into the same character.
            if let Some(&selected) = scene
                .feel_overrides
                .get("loco.mannequin_preset_index")
                .filter(|x| x.is_finite())
            {
                id = *StandardCharacterId::ALL.get(selected.round() as usize)?;
            }
            if let Some(&selected) = scene
                .feel_overrides
                .get("loco.rig_dialect_index")
                .filter(|x| x.is_finite())
            {
                src_dialect = *DIALECTS.get(selected.round() as usize)?;
            }
        }
        let mut spec = id.spec();
        spec.dialect = src_dialect;
        let a_pose = prop_str(node, "bind_stance") == Some("A-Pose");
        let stance = if knob(scene, "loco.bind_stance_a_pose", u8::from(a_pose) as f32) >= 0.5 {
            BindStance::APose45
        } else {
            BindStance::TPose
        };
        let source = build_procedural_bind_skeleton_with_stance(&spec, stance);
        let mut dst = StandardCharacterId::AndreasXirtusGraphene.spec();
        dst.dialect = dialect(prop_str(hub, "target_dialect")?)?;
        let target_stance = match dst.dialect {
            RigDialect::Ue5Mannequin | RigDialect::MhxDaz => BindStance::APose45,
            _ => BindStance::TPose,
        };
        let target = build_procedural_bind_skeleton_with_stance(&dst, target_stance);
        // Compare equivalent stances when calibrating. Otherwise a walk
        // authored on an A-pose maps to outstretched arms on a T-pose.
        // The public destination skeleton retains its native bind.
        let retarget = if stance != target_stance
            && prop_bool(hub, "auto_align_bind_stance").unwrap_or(true)
        {
            let aligned = build_procedural_bind_skeleton_with_stance(&dst, stance);
            OwnSkinRetargeter::calibrate(&source, &aligned)
        } else {
            OwnSkinRetargeter::calibrate(&source, &target)
        };
        let pelvis = source.find_by_canonical(Bone::Pelvis)?;
        let mut rig = HumanoidRigMap::from_skeleton(
            source.joints.iter().map(|b| b.name.clone()).collect(),
            source.joints.iter().map(|b| b.parent).collect(),
            source
                .joints
                .iter()
                .map(|b| JointTrs::from_tr(b.local_translation, b.local_rotation))
                .collect(),
        );
        // Map by anatomical identity, including dialects whose names differ
        // from the clip crafter's generic name classifier.
        use Bone::*;
        rig.slot_indices = [
            Pelvis,
            Spine01,
            Spine02,
            Spine03,
            Neck,
            Head,
            LeftClavicle,
            LeftUpperArm,
            LeftLowerArm,
            LeftHand,
            RightClavicle,
            RightUpperArm,
            RightLowerArm,
            RightHand,
            LeftThigh,
            LeftCalf,
            LeftFoot,
            LeftToe,
            RightThigh,
            RightCalf,
            RightFoot,
            RightToe,
        ]
        .map(|bone| source.find_by_canonical(bone));
        // Author the clips on a relaxed idle posture. Forearms in the
        // procedural asset binds extend along local ±X. Their elbow hinge
        // axis is ±Y, whereas the clip crafter assumes a downward limb.
        let elbows = [
            (source.find_by_canonical(LeftLowerArm)?, 1.),
            (source.find_by_canonical(RightLowerArm)?, -1.),
        ];
        for (upper, sign) in [(LeftUpperArm, 1.), (RightUpperArm, -1.)] {
            rig.rest_poses[source.find_by_canonical(upper)?].rotation =
                Quat::from_rotation_z(-sign * 1.36);
        }
        let mut mask = BoneFeatherMask::new(rig.bone_count(), 1.);
        for (i, joint) in source.joints.iter().enumerate() {
            let (name, default) = match joint.canonical {
                Some(Spine01) => ("loco.mask.spine_01", 0.35),
                Some(Spine02) => ("loco.mask.spine_02", 0.65),
                Some(Head | Neck | Neck02) => ("loco.mask.head_look", 1.),
                Some(
                    LeftClavicle | RightClavicle | LeftUpperArm | RightUpperArm | LeftLowerArm
                    | RightLowerArm,
                ) => ("loco.mask.arms", 0.9),
                _ => continue,
            };
            mask.set_weight(i, knob(scene, name, default).clamp(0., 1.));
        }
        let style = GaitStyleKnobs::from(match prop_str(node, "gait_preset") {
            Some("hipster_swagger") => GaitArchetype::HipsterSwaggerWalk,
            Some("heavy_brawler") => GaitArchetype::HeavyBrawlerStride,
            Some("stealth_crouch") => GaitArchetype::StealthCrouchWalk,
            Some("athletic_sprint") => GaitArchetype::HeroicSprint,
            _ => GaitArchetype::NeutralWalk,
        });
        let cadence = knob(scene, "loco.craft.cadence_hz", style.cadence_hz).clamp(0.8, 3.6);
        let clips = [("Walk", 1.5, 1.), ("Jog", 2.6, 1.23), ("Sprint", 3.8, 1.55)].map(
            |(name, stride, rate)| {
                let mut k = style;
                k.cadence_hz = cadence * rate;
                k.stride_length_m = stride;
                k.vertical_bounce_m =
                    knob(scene, "loco.craft.vertical_bounce", k.vertical_bounce_m).clamp(0., 0.25);
                k.arm_swing_rad =
                    knob(scene, "loco.craft.arm_swing", k.arm_swing_rad).clamp(0., 1.5);
                k.crouch_depth_m =
                    knob(scene, "loco.craft.crouch_depth", k.crouch_depth_m).clamp(0., 0.8);
                k.torso_lean_rad =
                    knob(scene, "loco.craft.torso_lean", k.torso_lean_rad).clamp(-0.5, 0.8);
                // These studio dials are relative to the gait's native amplitudes.
                k.hip_sway_rad *= knob(scene, "loco.craft.hip_sway", 0.45).clamp(0., 1.5) / 0.45;
                k.shoulder_swagger_rad *=
                    knob(scene, "loco.craft.shoulder_swagger", 0.4).clamp(0., 1.5) / 0.4;
                let mut clip = LocomotionClipCrafter::synthesize_clip(name, k, &rig, 60., 1);
                for frame in &mut clip.frames {
                    for (i, sign) in elbows {
                        let q = &mut frame.joints[i].rotation;
                        let basis = Quat::from_rotation_z(sign * std::f32::consts::FRAC_PI_2);
                        *q = (basis * *q * basis.inverse()).normalize();
                    }
                }
                clip
            },
        );
        let pose = rig.rest_pose();
        let retargeted =
            retarget.retarget_pose(&source.local_rotations(), source.root_translation());
        Some(Self {
            id: node.id,
            source,
            target,
            pose,
            retargeted,
            positions: Vec::new(),
            stride_scale: 1.,
            transform: JointTrs::new(
                prop_vec3(node, "position").unwrap_or_default(),
                prop_quat(node, "rotation").unwrap_or(Quat::IDENTITY),
                prop_vec3(node, "scale").unwrap_or(Vec3::ONE),
            ),
            inertial: BonePoseInertializer::new(rig.bone_count()),
            rig,
            mask,
            clips,
            retarget,
            pelvis,
            scale_hips: switch(scene, hub, "leg_ratio_pelvis_scale")
                && prop_bool(node, "leg_ratio_pelvis_scale").unwrap_or(true),
        })
    }
}

fn clip_index(i: usize) -> usize {
    i.saturating_sub(4)
}

#[derive(Clone, Debug)]
pub struct Locomotion {
    actors: Vec<Mannequin>,
    available: [bool; 7],
    xy: Vec2,
    weights: [f32; 7],
    clock: FootPhaseSyncGroup,
    sync: bool,
    stride: bool,
    orient: bool,
    blend_sec: f32,
    transition: bool,
    tick: u64,
    /// Shared left and right heel strike counts.
    pub heel_strikes: [u64; 2],
}

impl Locomotion {
    pub(super) fn hydrate(scene: &IrScene) -> Option<Self> {
        let tree = scene
            .nodes
            .values()
            .find(|n| n.class_name == "AnimationTree" && has_group(n, "locomotion"))?;
        let hub = scene
            .connections
            .iter()
            .find(|c| c.to_node == tree.id && c.signal_name == "retarget_profile_changed")
            .and_then(|c| scene.nodes.get(&c.from_node))
            .filter(|n| n.class_name == "Skeleton3D")?;
        let actors: Vec<_> = scene
            .nodes
            .values()
            .filter(|n| {
                n.class_name == "StandardMannequin3D"
                    && scene.connections.iter().any(|c| {
                        c.from_node == tree.id
                            && c.to_node == n.id
                            && c.signal_name == "blend_updated"
                    })
            })
            .filter_map(|n| Mannequin::from_node(scene, n, hub))
            .collect();
        let samples = prop_string_array(tree, "sample_points");
        let available = POINTS.map(|(name, _, _)| samples.iter().any(|s| s == name));
        if !available.contains(&true) {
            return None;
        }
        let mut clock = FootPhaseSyncGroup::new(&tree.name);
        clock.phase = knob(scene, "loco.foot_phase", 0.).rem_euclid(1.);
        let leader = actors.first()?;
        for (i, (name, _, _)) in POINTS.iter().enumerate() {
            let clip = &leader.clips[clip_index(i)];
            clock.add_clip(
                *name,
                clip.duration,
                clip.authored_speed_mps,
                clip.sync_markers.clone(),
            );
        }
        let read = |key: &str, default| {
            knob(
                scene,
                &format!("loco.{key}"),
                prop_f32(tree, key).unwrap_or(default),
            )
        };
        let mut stage = Self {
            actors,
            available,
            xy: Vec2::ZERO,
            weights: [0.; 7],
            clock,
            sync: prop_bool(tree, "foot_phase_sync").unwrap_or(true),
            stride: switch(scene, tree, "stride_warp"),
            orient: switch(scene, tree, "orientation_warp"),
            blend_sec: read("inertial_blend_sec", 0.18).clamp(0., 0.6),
            transition: false,
            tick: 0,
            heel_strikes: [0; 2],
        };
        stage.set_blend(read("blend_x", 0.), read("blend_y", 0.));
        stage.transition = false;
        stage.sample(0.);
        Some(stage)
    }

    pub fn mannequins(&self) -> &[Mannequin] {
        &self.actors
    }
    pub fn phase(&self) -> f32 {
        self.clock.phase
    }
    pub fn weights(&self) -> [f32; 7] {
        self.weights
    }
    pub fn blend(&self) -> Vec2 {
        self.xy
    }

    /// Select movement on the AnimationTree canvas, preserving current foot phase.
    pub fn set_blend(&mut self, x: f32, y: f32) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        let xy = Vec2::new(x.clamp(-1., 1.), y.clamp(-1., 1.5));
        // Continuously moving the stick must not restart a zero-time
        // residual every frame, which would freeze the displayed pose.
        self.transition |=
            xy != self.xy && (!self.actors[0].inertial.is_active() || xy.distance(self.xy) > 0.25);
        self.xy = xy;
        // Exact sample hits are one-hot. Elsewhere use normalized radial
        // weights, excluding points absent from this AnimationTree.
        let mut w = [0.; 7];
        for (i, (_, x, y)) in POINTS.into_iter().enumerate() {
            if !self.available[i] {
                continue;
            }
            let d = xy.distance_squared(Vec2::new(x, y));
            if d < 1e-5 {
                w.fill(0.);
                w[i] = 1.;
                break;
            }
            w[i] = (d + 0.035).recip();
        }
        let total: f32 = w.iter().sum();
        self.weights = w.map(|v| v / total);
        for (entry, weight) in self.clock.entries.iter_mut().zip(self.weights) {
            entry.weight = weight;
        }
        self.clock.playback_rate_scale = 1. - self.weights[0];
    }

    pub(super) fn step(&mut self, tick: u64) {
        let dt = tick.saturating_sub(self.tick) as f32 * FIXED_DT_120HZ;
        self.tick = tick;
        let (_, events) = self.clock.advance_with_events(dt);
        for event in events {
            match event {
                FootSyncEventKind::LeftHeelStrike => self.heel_strikes[0] += 1,
                FootSyncEventKind::RightHeelStrike => self.heel_strikes[1] += 1,
                _ => {}
            }
        }
        self.sample(dt);
    }

    fn sample(&mut self, dt: f32) {
        let travel = Vec3::new(self.xy.x, 0., self.xy.y);
        for actor in &mut self.actors {
            let rest = actor.rig.rest_pose();
            let mut pose = rest.clone();
            let mut total = self.weights[0];
            let mut authored = 0.;
            let mut blended_dir = Vec3::ZERO;
            for (i, &weight) in self.weights.iter().enumerate().skip(1) {
                if weight == 0. {
                    continue;
                }
                let clip = &actor.clips[clip_index(i)];
                let mut next = if self.sync {
                    clip.sample_pose_at_phase(self.clock.phase)
                } else {
                    clip.sample_pose(self.tick as f32 * FIXED_DT_120HZ)
                };
                // Rotate the gait's local leg arcs around +Y rather than
                // turning the whole body away from its facing direction.
                let (_, x, z) = POINTS[i];
                let dir = Vec3::new(x, 0., z).normalize();
                let yaw = Quat::from_rotation_y(x.atan2(z));
                for bone in [
                    Bone::LeftThigh,
                    Bone::RightThigh,
                    Bone::LeftCalf,
                    Bone::RightCalf,
                    Bone::LeftFoot,
                    Bone::RightFoot,
                ] {
                    if let Some(j) = actor.source.find_by_canonical(bone) {
                        let q = &mut next.joints[j].rotation;
                        *q = yaw * *q * yaw.inverse();
                    }
                }
                total += weight;
                pose = pose.slerp(&next, weight / total);
                authored += weight * clip.authored_speed_mps;
                blended_dir += dir * weight;
            }
            pose = blend_layered_per_bone(&rest, &pose, &actor.mask, 1.);
            if self.orient && travel.length_squared() > 1e-6 && blended_dir.length_squared() > 1e-6
            {
                let correction = travel.x.atan2(travel.z) - blended_dir.x.atan2(blended_dir.z);
                OrientationWarper::warp_pose_direct(
                    &mut pose,
                    &actor.rig,
                    correction.sin().atan2(correction.cos()),
                    [0.45, 0.32, 0.23],
                );
            }
            actor.stride_scale = 1.;
            if self.stride && authored > 0.01 && travel.length_squared() > 1e-6 {
                let speed = travel.length() * 2. * actor.clips[0].authored_speed_mps;
                if let Some(warp) = StrideWarper::default().apply_to_pose(
                    &mut pose,
                    &actor.rig,
                    travel.normalize(),
                    speed,
                    authored,
                ) {
                    actor.stride_scale = warp.stride_scale;
                }
            }
            if self.transition && self.blend_sec > 0. {
                actor
                    .inertial
                    .trigger_transition(&actor.pose, &[], &pose, &[], self.blend_sec);
            }
            actor.pose = actor.inertial.advance_and_apply(dt, &pose);
            let rotations: Vec<_> = actor.pose.joints.iter().map(|j| j.rotation).collect();
            let hips = actor.pose.joints[actor.pelvis].translation;
            actor.retargeted = actor.retarget.retarget_pose(&rotations, hips);
            if !actor.scale_hips {
                actor.retargeted.hips_translation =
                    actor.target.root_translation() + (hips - actor.source.root_translation());
            }
            actor.positions = actor
                .target
                .world_transforms(
                    &actor.retargeted.local_rotations,
                    Some(actor.retargeted.hips_translation),
                )
                .into_iter()
                .map(|(p, _)| {
                    actor.transform.translation
                        + actor.transform.rotation * (actor.transform.scale * p)
                })
                .collect();
        }
        self.transition = false;
    }

    pub(super) fn hash_into(&self, hash: &mut u64) {
        fnv1a_f32(hash, self.xy.x);
        fnv1a_f32(hash, self.xy.y);
        fnv1a_f32(hash, self.phase());
        for w in self.weights {
            fnv1a_f32(hash, w);
        }
        for n in self.heel_strikes {
            fnv1a_u64(hash, n);
        }
        for a in &self.actors {
            fnv1a_u64(
                hash,
                u64::from(a.id.index) << 32 | u64::from(a.id.generation.get()),
            );
            fnv1a_f32(hash, a.stride_scale);
            for j in &a.pose.joints {
                fnv1a_vec3(hash, j.translation);
                fnv1a_quat(hash, j.rotation);
            }
            for (&p, &q) in a.positions.iter().zip(&a.retargeted.local_rotations) {
                fnv1a_vec3(hash, p);
                fnv1a_quat(hash, q);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const FIXTURE: &str =
        include_str!("../../../../templates/standard-heroes/mannequin_locomotion_showcase.fscn");
    fn scene() -> IrScene {
        IrScene::from_fscn_str(FIXTURE).unwrap()
    }
    fn stage(knobs: &[(&str, f64)]) -> Locomotion {
        let mut s = scene();
        for &(key, value) in knobs {
            s.feel_overrides.insert(key.to_string(), value);
        }
        Locomotion::hydrate(&s).unwrap()
    }
    fn hash(l: &Locomotion) -> u64 {
        let mut h = 0xcbf29ce484222325;
        l.hash_into(&mut h);
        h
    }

    #[test]
    fn connected_mannequins_retarget_in_sync_and_replay_exactly() {
        let mut a = stage(&[]);
        let mut b = stage(&[]);
        assert_eq!(a.mannequins().len(), 2);
        assert_eq!(a.weights(), [0., 1., 0., 0., 0., 0., 0.]);
        assert_eq!(a.phase(), 0.25);
        for actor in a.mannequins() {
            let joint = |bone| actor.positions[actor.target.find_by_canonical(bone).unwrap()];
            for (upper, lower) in [
                (Bone::LeftUpperArm, Bone::LeftLowerArm),
                (Bone::RightUpperArm, Bone::RightLowerArm),
            ] {
                assert!(joint(upper).y - joint(lower).y > 0.23);
            }
        }
        let start = a.clone();
        for tick in 1..=240 {
            a.step(tick);
            b.step(tick);
            assert_eq!(hash(&a), hash(&b));
            for actor in a.mannequins() {
                assert_eq!(actor.pose.len(), 25);
                assert_eq!(actor.positions.len(), 54);
                assert!(actor.retarget.mapped_target_joint_count() >= 20);
                assert!(
                    actor
                        .retargeted
                        .local_rotations
                        .iter()
                        .all(|q| q.is_normalized())
                );
                assert!(actor.positions.iter().all(|p| p.is_finite()));
            }
        }
        assert_eq!(a.heel_strikes, [3, 4]);
        assert!((a.phase() - 0.95).abs() < 1e-4);
        for (actor, initial) in a.mannequins().iter().zip(start.mannequins()) {
            let foot = actor.target.find_by_canonical(Bone::LeftFoot).unwrap();
            assert!(actor.positions[foot].distance(initial.positions[foot]) > 0.1);
        }
        let [left, right] = a.mannequins() else {
            unreachable!()
        };
        assert!(left.positions[0].x < -1. && right.positions[0].x > 1.);
        assert_ne!(left.pose.joints[0].rotation, right.pose.joints[0].rotation);
    }

    #[test]
    fn blend_changes_phase_rate_and_quintic_transition_preserves_pose() {
        let mut a = stage(&[("loco.blend_y", 0.)]);
        a.step(1);
        assert_eq!(a.phase(), 0.25);
        let idle = a.mannequins()[0].pose.clone();
        a.set_blend(-0.45, 0.4);
        assert!((a.weights().iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert!(a.weights()[3] > a.weights()[4]);
        a.step(2);
        let actor = &a.mannequins()[0];
        assert!(actor.inertial.is_active());
        for (a, b) in actor.pose.joints.iter().zip(&idle.joints) {
            assert!(a.rotation.dot(b.rotation).abs() > 0.9999);
            assert!(a.translation.distance(b.translation) < 1e-4);
        }
        for tick in 3..=40 {
            a.step(tick);
        }
        assert!(!a.mannequins()[0].inertial.is_active());
        assert_ne!(a.mannequins()[0].pose, idle);
        a.set_blend(0., 1.45);
        assert_eq!(a.weights()[6], 1.);
        assert!(a.clock.effective_frequency_hz() > 2.5);
    }

    #[test]
    fn knobs_change_the_expected_joints_and_motion() {
        let default = stage(&[("loco.foot_phase", 0.)]);
        let masked = stage(&[("loco.foot_phase", 0.), ("loco.mask.arms", 0.)]);
        let a = &default.mannequins()[0];
        let b = &masked.mannequins()[0];
        let arm = a.source.find_by_canonical(Bone::RightUpperArm).unwrap();
        assert_ne!(a.pose.joints[arm], b.pose.joints[arm]);
        assert!(
            b.pose.joints[arm]
                .rotation
                .dot(b.rig.rest_poses[arm].rotation)
                .abs()
                > 0.99999
        );
        let mut slow = stage(&[
            ("loco.craft.cadence_hz", 1.),
            ("loco.craft.crouch_depth", 0.2),
        ]);
        assert!(
            slow.mannequins()[0].pose.joints[0].translation.y
                < a.pose.joints[0].translation.y - 0.1
        );
        for tick in 1..=60 {
            slow.step(tick);
        }
        assert!((slow.phase() - 0.75).abs() < 1e-5);
        let warped = stage(&[("loco.blend_x", 0.37), ("loco.blend_y", 0.8)]);
        let raw = stage(&[
            ("loco.blend_x", 0.37),
            ("loco.blend_y", 0.8),
            ("loco.stride_warp", 0.),
            ("loco.orientation_warp", 0.),
        ]);
        assert_ne!(warped.mannequins()[0].stride_scale, 1.);
        assert_ne!(
            warped.mannequins()[0].pose.joints[0].rotation,
            raw.mannequins()[0].pose.joints[0].rotation
        );
    }

    #[test]
    fn continuous_stick_updates_keep_animating_and_retarget_scale_is_optional() {
        let mut a = stage(&[]);
        let mut b = stage(&[("loco.leg_ratio_pelvis_scale", 0.)]);
        let start = a.mannequins()[0].positions.clone();
        for tick in 1..=18 {
            for stage in [&mut a, &mut b] {
                stage.set_blend(tick as f32 * 0.01, 0.5);
                stage.step(tick);
            }
        }
        let actor = &a.mannequins()[0];
        let ankle = actor.target.find_by_canonical(Bone::RightFoot).unwrap();
        assert!(actor.positions[ankle].distance(start[ankle]) > 0.05);
        let scaled = &a.mannequins()[1];
        let raw = &b.mannequins()[1];
        let delta = |m: &Mannequin| m.retargeted.hips_translation - m.target.root_translation();
        assert!(delta(raw).length() > 0.005);
        assert_ne!(delta(scaled), delta(raw));
        assert!((delta(scaled) - delta(raw) * scaled.retarget.leg_length_scale()).length() < 1e-5);
    }

    #[test]
    fn only_connected_nodes_receive_animation() {
        let mut s = scene();
        let companion = s
            .nodes
            .values()
            .find(|n| has_group(n, "companions"))
            .unwrap()
            .id;
        s.connections.retain(|c| c.to_node != companion);
        assert_eq!(Locomotion::hydrate(&s).unwrap().mannequins().len(), 1);
        s.connections.clear();
        assert!(Locomotion::hydrate(&s).is_none());
    }
}
