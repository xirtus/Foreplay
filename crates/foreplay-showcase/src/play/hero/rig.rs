//! 30-joint character rig: bind skeleton, local-rotation poses, forward
//! kinematics, analytic two-bone IK and CPU linear-blend skinning.
//!
//! The first 24 joints follow the Fernbank player hierarchy
//! (Mirrors `build_player_skeleton_mixamo` (foreplay-assets/src/fernbank_player_rig.rs):
//! root, hips, 3 spine joints, neck, head, clavicle/arm/forearm/hand per side,
//! thigh/shin/foot/toe per side). `HeadTop_End` becomes a jaw joint (talking)
//! and the rig adds two finger joints plus a thumb per hand (grips).
//!
//! Character space: +Y up, +Z forward, +X is the character's LEFT; feet on y = 0.
//! Bind rotations are identity, so every joint's local frame is
//! axis-aligned with character space in the bind pose; a pose is just a
//! local rotation per joint plus a hips translation.

use bevy_math::{Mat4, Quat, Vec3};

pub const ROOT: usize = 0;
pub const HIPS: usize = 1;
pub const SPINE: usize = 2;
pub const SPINE1: usize = 3;
pub const CHEST: usize = 4;
pub const NECK: usize = 5;
pub const HEAD: usize = 6;
pub const JAW: usize = 7;
pub const L_CLAV: usize = 8;
pub const L_UARM: usize = 9;
pub const L_FARM: usize = 10;
pub const L_HAND: usize = 11;
pub const R_CLAV: usize = 12;
pub const R_UARM: usize = 13;
pub const R_FARM: usize = 14;
pub const R_HAND: usize = 15;
pub const L_THIGH: usize = 16;
pub const L_SHIN: usize = 17;
pub const L_FOOT: usize = 18;
pub const L_TOE: usize = 19;
pub const R_THIGH: usize = 20;
pub const R_SHIN: usize = 21;
pub const R_FOOT: usize = 22;
pub const R_TOE: usize = 23;
pub const L_FING1: usize = 24;
pub const L_FING2: usize = 25;
pub const L_THUMB: usize = 26;
pub const R_FING1: usize = 27;
pub const R_FING2: usize = 28;
pub const R_THUMB: usize = 29;
pub const NJ: usize = 30;

pub const PARENT: [usize; NJ] = [
    usize::MAX, ROOT, HIPS, SPINE, SPINE1, CHEST, NECK, HEAD, // 0..7
    CHEST, L_CLAV, L_UARM, L_FARM, // 8..11
    CHEST, R_CLAV, R_UARM, R_FARM, // 12..15
    HIPS, L_THIGH, L_SHIN, L_FOOT, // 16..19
    HIPS, R_THIGH, R_SHIN, R_FOOT, // 20..23
    L_HAND, L_FING1, L_HAND, // 24..26
    R_HAND, R_FING1, R_HAND, // 27..29
];

pub const JOINT_NAMES: [&str; NJ] = [
    "root", "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "Jaw", "LeftShoulder", "LeftArm", "LeftForeArm",
    "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot",
    "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "LeftFingers1", "LeftFingers2",
    "LeftThumb", "RightFingers1", "RightFingers2", "RightThumb",
];

/// Arm drop below horizontal in the bind (A) pose.
pub const ARM_DROP: f32 = 62.0 * std::f32::consts::PI / 180.0;

/// Proportions that shape a skeleton (and the body built around it).
#[derive(Clone, Copy, Debug)]
pub struct Proportions {
    pub height: f32,
    /// Half width between the shoulder joints (m, at 1.82 m reference).
    pub shoulder_half: f32,
    /// Half width between the hip joints.
    pub hip_half: f32,
    /// Leg length factor (1 = reference).
    pub leg: f32,
    /// Arm length factor.
    pub arm: f32,
}

impl Proportions {
    /// Andreas Xirtus: 1.82 m, shoulder width ratio 0.245, hip width ratio 0.115
    /// (Mirrors `standard_mannequin_spec(AndreasXirtus)` (foreplay-assets/src/mannequins.rs)).
    pub fn andreas() -> Self {
        Self { height: 1.82, shoulder_half: 0.168, hip_half: 0.5 * 0.115 * 1.82 * 0.9, leg: 1.0, arm: 1.0 }
    }
}

/// Bind skeleton: world (character-space) joint positions.
#[derive(Clone, Debug)]
pub struct Skeleton {
    pub bind: [Vec3; NJ],
    pub prop: Proportions,
}

/// Unit direction of the left upper arm in the bind pose.
pub fn arm_dir(side: f32) -> Vec3 {
    Vec3::new(side * ARM_DROP.cos(), -ARM_DROP.sin(), 0.0)
}
/// Palm normal in the bind pose (points towards the body / down).
pub fn palm_dir(side: f32) -> Vec3 {
    Vec3::new(-side * ARM_DROP.sin(), -ARM_DROP.cos(), 0.0)
}

impl Skeleton {
    pub fn new(prop: Proportions) -> Self {
        let s = prop.height / 1.82;
        let mut b = [Vec3::ZERO; NJ];
        let leg = prop.leg;
        // vertical landmarks scale with height; legs stretch the lower body
        let hip_y = 0.985 * s * leg + (1.0 - leg) * 0.0;
        b[ROOT] = Vec3::ZERO;
        b[HIPS] = Vec3::new(0.0, hip_y, 0.0);
        let up = |y: f32| hip_y + (y - 0.985) * s;
        b[SPINE] = Vec3::new(0.0, up(1.085), -0.008 * s);
        b[SPINE1] = Vec3::new(0.0, up(1.195), -0.014 * s);
        b[CHEST] = Vec3::new(0.0, up(1.315), -0.012 * s);
        b[NECK] = Vec3::new(0.0, up(1.505), -0.028 * s);
        b[HEAD] = Vec3::new(0.0, up(1.615), -0.012 * s);
        b[JAW] = Vec3::new(0.0, up(1.655), 0.005 * s);
        let ua = 0.300 * s * prop.arm;
        let fa = 0.262 * s * prop.arm;
        for (side, clav, uarm, farm, hand, f1, f2, th) in [
            (1.0f32, L_CLAV, L_UARM, L_FARM, L_HAND, L_FING1, L_FING2, L_THUMB),
            (-1.0, R_CLAV, R_UARM, R_FARM, R_HAND, R_FING1, R_FING2, R_THUMB),
        ] {
            let a = arm_dir(side);
            let n = palm_dir(side);
            b[clav] = Vec3::new(side * 0.022 * s, up(1.462), -0.006 * s);
            b[uarm] = Vec3::new(side * prop.shoulder_half * s / 1.0, up(1.452), -0.024 * s);
            b[farm] = b[uarm] + a * ua;
            b[hand] = b[farm] + a * fa;
            b[f1] = b[hand] + a * 0.094 * s;
            b[f2] = b[f1] + a * 0.044 * s;
            b[th] = b[hand] + a * 0.022 * s + Vec3::Z * 0.026 * s + n * 0.008 * s;
        }
        for (side, thigh, shin, foot, toe) in [(1.0f32, L_THIGH, L_SHIN, L_FOOT, L_TOE), (-1.0, R_THIGH, R_SHIN, R_FOOT, R_TOE)] {
            b[thigh] = Vec3::new(side * prop.hip_half * s, hip_y - 0.035 * s, 0.004 * s);
            b[shin] = Vec3::new(side * (prop.hip_half * s + 0.004), 0.515 * s * leg, 0.012 * s);
            b[foot] = Vec3::new(side * (prop.hip_half * s + 0.006), 0.084 * s, -0.022 * s);
            b[toe] = Vec3::new(side * (prop.hip_half * s + 0.018), 0.024 * s, 0.118 * s);
        }
        Self { bind: b, prop }
    }

    pub fn scale(&self) -> f32 {
        self.prop.height / 1.82
    }

    /// Bone offset from parent in the bind pose.
    pub fn offset(&self, j: usize) -> Vec3 {
        if j == ROOT {
            self.bind[ROOT]
        } else {
            self.bind[j] - self.bind[PARENT[j]]
        }
    }
}

/// Local joint rotations (relative to the identity bind) + hips translation.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub rot: [Quat; NJ],
    /// Hips translation from the bind position (character space).
    pub hips: Vec3,
}

impl Default for Pose {
    fn default() -> Self {
        Self { rot: [Quat::IDENTITY; NJ], hips: Vec3::ZERO }
    }
}

impl Pose {
    /// Per-joint slerp / lerp blend.
    pub fn blend(&self, o: &Pose, t: f32) -> Pose {
        let t = t.clamp(0.0, 1.0);
        let mut r = *self;
        for j in 0..NJ {
            r.rot[j] = slerp_short(self.rot[j], o.rot[j], t);
        }
        r.hips = self.hips.lerp(o.hips, t);
        r
    }
}

pub fn slerp_short(a: Quat, b: Quat, t: f32) -> Quat {
    let b = if a.dot(b) < 0.0 { -b } else { b };
    a.slerp(b, t).normalize()
}

/// Global (character-space) joint transforms of a pose.
#[derive(Clone, Copy, Debug)]
pub struct Globals {
    pub pos: [Vec3; NJ],
    pub rot: [Quat; NJ],
}

impl Globals {
    pub fn solve(sk: &Skeleton, pose: &Pose) -> Self {
        let mut g = Globals { pos: [Vec3::ZERO; NJ], rot: [Quat::IDENTITY; NJ] };
        g.pos[ROOT] = sk.bind[ROOT];
        g.rot[ROOT] = pose.rot[ROOT];
        for j in 1..NJ {
            let p = PARENT[j];
            g.rot[j] = (g.rot[p] * pose.rot[j]).normalize();
            g.pos[j] = g.pos[p] + g.rot[p] * sk.offset(j);
            if j == HIPS {
                g.pos[j] += pose.hips;
            }
        }
        g
    }

    /// Skinning matrices (pose * inverse bind).
    pub fn skin_mats(&self, sk: &Skeleton) -> [Mat4; NJ] {
        let mut m = [Mat4::IDENTITY; NJ];
        for j in 0..NJ {
            m[j] = Mat4::from_rotation_translation(self.rot[j], self.pos[j]) * Mat4::from_translation(-sk.bind[j]);
        }
        m
    }

    /// World position of a point given in a joint's bind frame (character space at bind).
    pub fn xf_point(&self, sk: &Skeleton, j: usize, bind_point: Vec3) -> Vec3 {
        self.pos[j] + self.rot[j] * (bind_point - sk.bind[j])
    }
}

/// Rotation taking frame (dir0, up0) to frame (dir1, up1).
pub fn frame_rot(dir0: Vec3, up0: Vec3, dir1: Vec3, up1: Vec3) -> Quat {
    let m = |d: Vec3, u: Vec3| {
        let d = d.normalize();
        let s = d.cross(u).try_normalize().unwrap_or(d.any_orthonormal_vector());
        let u = s.cross(d);
        Quat::from_mat3(&bevy_math::Mat3::from_cols(d, u, s))
    };
    (m(dir1, up1) * m(dir0, up0).inverse()).normalize()
}

/// Analytic two-bone IK for chain `a -> b -> c` (e.g. thigh, shin, foot).
///
/// Rewrites `pose.rot[a]` and `pose.rot[b]` so the end joint reaches `target`
/// (clamped to reach), bending towards `pole` (character space). Returns the
/// reached end position.
pub fn two_bone_ik(sk: &Skeleton, pose: &mut Pose, a: usize, b: usize, c: usize, target: Vec3, pole: Vec3) -> Vec3 {
    let g = Globals::solve(sk, pose);
    let pa = g.pos[a];
    let l1 = sk.offset(b).length();
    let l2 = sk.offset(c).length();
    let to = target - pa;
    let d = to.length().clamp((l1 - l2).abs() + 1e-3, l1 + l2 - 1e-4);
    let dir = to.try_normalize().unwrap_or(Vec3::NEG_Y);
    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).sqrt();
    let pole_perp = (pole - dir * pole.dot(dir)).try_normalize().unwrap_or(dir.any_orthonormal_vector());
    let knee = pa + dir * (l1 * cos_a) + pole_perp * (l1 * sin_a);
    let end = pa + dir * d;
    // upper bone: map the bind bone + bind bend side onto the solved bone + pole side
    let b_upper = sk.offset(b);
    let b_lower = sk.offset(c);
    let up0 = bind_pole_of(a).reject_from(b_upper);
    let up1 = pole_perp.reject_from(knee - pa);
    let ga = frame_rot(b_upper, up0, knee - pa, if up1.length_squared() > 1e-10 { up1 } else { up0 });
    let parent_rot = g.rot[PARENT[a]];
    pose.rot[a] = (parent_rot.inverse() * ga).normalize();
    // lower bone: shortest arc from where the upper rotation carries it (keeps twist)
    let carried = ga * b_lower;
    let gb = (Quat::from_rotation_arc(carried.normalize(), (end - knee).normalize()) * ga).normalize();
    pose.rot[b] = (ga.inverse() * gb).normalize();
    end
}

/// Direction the middle joint bends towards in the bind pose, per chain root.
fn bind_pole_of(a: usize) -> Vec3 {
    match a {
        L_THIGH | R_THIGH => Vec3::Z,   // knees bend forward
        L_UARM | R_UARM => Vec3::NEG_Z, // elbows point back
        _ => Vec3::Z,
    }
}

/// Skinned vertex influences.
#[derive(Clone, Copy, Debug, Default)]
pub struct Influence {
    pub j: [u8; 4],
    pub w: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_pose_reproduces_bind() {
        let sk = Skeleton::new(Proportions::andreas());
        let g = Globals::solve(&sk, &Pose::default());
        for j in 0..NJ {
            assert!((g.pos[j] - sk.bind[j]).length() < 1e-5, "joint {j}");
        }
        assert!(sk.bind[HEAD].y > 1.55 && sk.bind[HEAD].y < 1.7);
    }

    #[test]
    fn leg_ik_reaches_target_and_bends_knee_forward() {
        let sk = Skeleton::new(Proportions::andreas());
        let mut pose = Pose::default();
        let target = sk.bind[L_FOOT] + Vec3::new(0.0, 0.25, 0.1);
        let end = two_bone_ik(&sk, &mut pose, L_THIGH, L_SHIN, L_FOOT, target, Vec3::Z);
        let g = Globals::solve(&sk, &pose);
        assert!((g.pos[L_FOOT] - target).length() < 2e-3, "{} vs {}", g.pos[L_FOOT], target);
        assert!((end - target).length() < 2e-3);
        // knee in front of the hip-ankle line
        let mid = (g.pos[L_THIGH] + g.pos[L_FOOT]) * 0.5;
        assert!(g.pos[L_SHIN].z > mid.z + 0.03, "knee {}", g.pos[L_SHIN]);
        // bone lengths preserved
        let l1 = (g.pos[L_SHIN] - g.pos[L_THIGH]).length();
        assert!((l1 - sk.offset(L_SHIN).length()).abs() < 1e-4);
    }

    #[test]
    fn arm_ik_points_elbow_back() {
        let sk = Skeleton::new(Proportions::andreas());
        let mut pose = Pose::default();
        let target = sk.bind[CHEST] + Vec3::new(0.15, -0.05, 0.35);
        two_bone_ik(&sk, &mut pose, L_UARM, L_FARM, L_HAND, target, Vec3::new(0.3, -0.6, -1.0));
        let g = Globals::solve(&sk, &pose);
        assert!((g.pos[L_HAND] - target).length() < 2e-3);
        assert!(g.pos[L_FARM].z < g.pos[L_HAND].z);
    }
}
