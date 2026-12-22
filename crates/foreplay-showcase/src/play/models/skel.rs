//! Skeletons of imported models, canonical (Mixamo-family) bone names and
//! pose retargeting with rest-pose correction.
//!
//! Every skeleton lives in its file's *scene space* (glTF: +Y up, the
//! character faces +Z, +X is its left). A joint's rest frame is whatever the
//! file stores (Mixamo T-pose, Meshy T-pose, our procedural A-pose rig); the
//! retarget works on scene-space rotations so differing local axes and rest
//! poses cancel out.

use bevy_math::{Mat4, Quat, Vec3};

/// Local transform of one joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trs {
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
}

impl Default for Trs {
    fn default() -> Self {
        Self { t: Vec3::ZERO, r: Quat::IDENTITY, s: Vec3::ONE }
    }
}

impl Trs {
    pub fn mat(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.s, self.r, self.t)
    }
}

/// The 22 bones every humanoid clip we use shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bone {
    Hips,
    Spine,
    Spine1,
    Spine2,
    Neck,
    Head,
    LShoulder,
    LArm,
    LForeArm,
    LHand,
    RShoulder,
    RArm,
    RForeArm,
    RHand,
    LUpLeg,
    LLeg,
    LFoot,
    LToe,
    RUpLeg,
    RLeg,
    RFoot,
    RToe,
}

pub const NB: usize = 22;

impl Bone {
    pub const ALL: [Bone; NB] = [
        Bone::Hips,
        Bone::Spine,
        Bone::Spine1,
        Bone::Spine2,
        Bone::Neck,
        Bone::Head,
        Bone::LShoulder,
        Bone::LArm,
        Bone::LForeArm,
        Bone::LHand,
        Bone::RShoulder,
        Bone::RArm,
        Bone::RForeArm,
        Bone::RHand,
        Bone::LUpLeg,
        Bone::LLeg,
        Bone::LFoot,
        Bone::LToe,
        Bone::RUpLeg,
        Bone::RLeg,
        Bone::RFoot,
        Bone::RToe,
    ];

    pub fn idx(self) -> usize {
        self as usize
    }

    /// The bone this one points at (its direction in the rest pose).
    pub fn child(self) -> Option<Bone> {
        use Bone::*;
        Some(match self {
            Hips => Spine,
            Spine => Spine1,
            Spine1 => Spine2,
            Spine2 => Neck,
            Neck => Head,
            LShoulder => LArm,
            LArm => LForeArm,
            LForeArm => LHand,
            RShoulder => RArm,
            RArm => RForeArm,
            RForeArm => RHand,
            LUpLeg => LLeg,
            LLeg => LFoot,
            LFoot => LToe,
            RUpLeg => RLeg,
            RLeg => RFoot,
            RFoot => RToe,
            Head | LHand | RHand | LToe | RToe => return None,
        })
    }

    /// The canonical parent bone (None for the hips).
    pub fn parent(self) -> Option<Bone> {
        use Bone::*;
        Some(match self {
            Hips => return None,
            Spine => Hips,
            Spine1 => Spine,
            Spine2 => Spine1,
            Neck => Spine2,
            Head => Neck,
            LShoulder | RShoulder => Spine2,
            LArm => LShoulder,
            LForeArm => LArm,
            LHand => LForeArm,
            RArm => RShoulder,
            RForeArm => RArm,
            RHand => RForeArm,
            LUpLeg | RUpLeg => Hips,
            LLeg => LUpLeg,
            LFoot => LLeg,
            LToe => LFoot,
            RLeg => RUpLeg,
            RFoot => RLeg,
            RToe => RFoot,
        })
    }

    /// Spine and above (incl. arms): the upper-body layer.
    pub fn upper(self) -> bool {
        !matches!(self, Bone::Hips | Bone::LUpLeg | Bone::LLeg | Bone::LFoot | Bone::LToe | Bone::RUpLeg | Bone::RLeg | Bone::RFoot | Bone::RToe)
    }
}

/// Lower-case joint name without rig prefixes and separators:
/// `mixamorig:LeftArm`, `mixamorigLeftArm`, `LeftArm` -> `leftarm`.
pub fn normalise(name: &str) -> String {
    let tail = name.rsplit(':').next().unwrap_or(name);
    let tail = tail.rsplit('|').next().unwrap_or(tail);
    let low: String = tail.chars().filter(|c| !matches!(c, '_' | ' ' | '.' | '-')).flat_map(|c| c.to_lowercase()).collect();
    let low = low.strip_prefix("mixamorig").unwrap_or(&low).to_string();
    low.strip_prefix("bip01").or_else(|| low.strip_prefix("def")).map(str::to_string).unwrap_or(low)
}

/// Bone for a normalised name (spine joints are resolved by depth instead,
/// see [`Skel::new`]: `Spine`, `Spine01`, `spine_03` mean different heights
/// in different rigs).
pub fn bone_of(norm: &str) -> Option<Bone> {
    use Bone::*;
    Some(match norm {
        "hips" | "hip" | "pelvis" => Hips,
        "neck" | "neck01" | "neck1" => Neck,
        "head" => Head,
        "leftshoulder" | "claviclel" | "lclavicle" => LShoulder,
        "leftarm" | "upperarml" | "leftupperarm" | "lupperarm" => LArm,
        "leftforearm" | "lowerarml" | "leftlowerarm" | "lforearm" => LForeArm,
        "lefthand" | "handl" | "lhand" => LHand,
        "rightshoulder" | "clavicler" | "rclavicle" => RShoulder,
        "rightarm" | "upperarmr" | "rightupperarm" | "rupperarm" => RArm,
        "rightforearm" | "lowerarmr" | "rightlowerarm" | "rforearm" => RForeArm,
        "righthand" | "handr" | "rhand" => RHand,
        "leftupleg" | "thighl" | "leftthigh" | "lthigh" => LUpLeg,
        "leftleg" | "calfl" | "leftcalf" | "lcalf" | "leftknee" => LLeg,
        "leftfoot" | "footl" | "lfoot" => LFoot,
        "lefttoebase" | "lefttoe" | "balll" | "ltoe" => LToe,
        "rightupleg" | "thighr" | "rightthigh" | "rthigh" => RUpLeg,
        "rightleg" | "calfr" | "rightcalf" | "rcalf" | "rightknee" => RLeg,
        "rightfoot" | "footr" | "rfoot" => RFoot,
        "righttoebase" | "righttoe" | "ballr" | "rtoe" => RToe,
        _ => return None,
    })
}

/// One joint.
#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    /// Parent joint (always an earlier index), or None for a root.
    pub parent: Option<usize>,
    pub rest: Trs,
}

/// A skeleton in topological order (parents before children).
#[derive(Clone, Debug)]
pub struct Skel {
    pub joints: Vec<Joint>,
    /// Scene transform above each root joint (the file's `Armature` node:
    /// often a 0.01 scale and a +90 deg X rotation). Identity for non-roots.
    pub base: Vec<Mat4>,
    /// Joint index of each canonical bone.
    pub bones: [Option<usize>; NB],
    /// Canonical bone of each joint.
    pub bone_of: Vec<Option<Bone>>,
    /// Scene-space rest transforms.
    pub rest_global: Vec<Mat4>,
    /// Scene-space rest rotations (scale removed).
    pub rest_rot: Vec<Quat>,
    /// Scene-space rest positions.
    pub rest_pos: Vec<Vec3>,
}

impl Skel {
    /// Build from joints in any order (`parent` indexes the same list) and the
    /// scene transform above each joint whose parent is not a joint.
    pub fn new(mut joints: Vec<Joint>, mut base: Vec<Mat4>) -> Self {
        // topological order
        let n = joints.len();
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut placed = vec![false; n];
        while order.len() < n {
            let before = order.len();
            for i in 0..n {
                if !placed[i] && joints[i].parent.is_none_or(|p| placed[p]) {
                    placed[i] = true;
                    order.push(i);
                }
            }
            if order.len() == before {
                // a cycle: cut it
                for (i, p) in placed.iter_mut().enumerate() {
                    if !*p {
                        *p = true;
                        joints[i].parent = None;
                        order.push(i);
                    }
                }
            }
        }
        let mut new_of = vec![0usize; n];
        for (k, &o) in order.iter().enumerate() {
            new_of[o] = k;
        }
        let mut js: Vec<Joint> = order.iter().map(|&o| joints[o].clone()).collect();
        for j in &mut js {
            j.parent = j.parent.map(|p| new_of[p]);
        }
        base = order.iter().map(|&o| base[o]).collect();
        let joints = js;
        // rest globals
        let mut rest_global = vec![Mat4::IDENTITY; n];
        for j in 0..n {
            let parent = joints[j].parent.map(|p| rest_global[p]).unwrap_or(base[j]);
            rest_global[j] = parent * joints[j].rest.mat();
        }
        let rest_rot: Vec<Quat> = rest_global.iter().map(|m| m.to_scale_rotation_translation().1.normalize()).collect();
        let rest_pos: Vec<Vec3> = rest_global.iter().map(|m| m.w_axis.truncate()).collect();
        // canonical bones
        let mut bone_of_j: Vec<Option<Bone>> = joints.iter().map(|j| bone_of(&normalise(&j.name))).collect();
        // keep only the first (shallowest) joint per bone
        let depth = |mut j: usize| {
            let mut d = 0;
            while let Some(p) = joints[j].parent {
                j = p;
                d += 1;
            }
            d
        };
        let mut bones: [Option<usize>; NB] = [None; NB];
        for j in 0..n {
            if let Some(b) = bone_of_j[j] {
                match bones[b.idx()] {
                    Some(k) if depth(k) <= depth(j) => bone_of_j[j] = None,
                    Some(k) => {
                        bone_of_j[k] = None;
                        bones[b.idx()] = Some(j);
                    }
                    None => bones[b.idx()] = Some(j),
                }
            }
        }
        // spine chain by depth between the hips and the neck
        let neck = bones[Bone::Neck.idx()];
        let mut chain: Vec<usize> = Vec::new();
        if let Some(neck) = neck {
            let mut j = joints[neck].parent;
            while let Some(k) = j {
                if Some(k) == bones[Bone::Hips.idx()] {
                    break;
                }
                chain.push(k);
                j = joints[k].parent;
            }
            chain.reverse();
        } else {
            let mut sp: Vec<usize> = (0..n).filter(|&j| normalise(&joints[j].name).starts_with("spine")).collect();
            sp.sort_by_key(|&j| depth(j));
            chain = sp;
        }
        if !chain.is_empty() {
            let last = chain.len() - 1;
            let picks: Vec<(Bone, usize)> = match chain.len() {
                1 => vec![(Bone::Spine, 0)],
                2 => vec![(Bone::Spine, 0), (Bone::Spine2, 1)],
                _ => vec![(Bone::Spine, 0), (Bone::Spine1, last / 2), (Bone::Spine2, last)],
            };
            for (b, k) in picks {
                let j = chain[k];
                if bone_of_j[j].is_none() {
                    bone_of_j[j] = Some(b);
                    bones[b.idx()] = Some(j);
                }
            }
        }
        Self { joints, base, bones, bone_of: bone_of_j, rest_global, rest_rot, rest_pos }
    }

    pub fn len(&self) -> usize {
        self.joints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    pub fn bone(&self, b: Bone) -> Option<usize> {
        self.bones[b.idx()]
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        let n = normalise(name);
        self.joints.iter().position(|j| normalise(&j.name) == n)
    }

    /// Height of the hips above the lowest toe / foot in the rest pose.
    pub fn hips_height(&self) -> f32 {
        let h = self.bone(Bone::Hips).map(|j| self.rest_pos[j].y).unwrap_or(1.0);
        let floor = [Bone::LToe, Bone::RToe, Bone::LFoot, Bone::RFoot].iter().filter_map(|b| self.bone(*b)).map(|j| self.rest_pos[j].y).fold(f32::MAX, f32::min);
        let floor = if floor == f32::MAX { 0.0 } else { floor };
        (h - floor).max(1e-3)
    }

    /// Rest local transforms.
    pub fn rest_pose(&self) -> Vec<Trs> {
        self.joints.iter().map(|j| j.rest).collect()
    }

    /// Scene-space joint matrices of a local pose.
    pub fn globals(&self, local: &[Trs], out: &mut Vec<Mat4>) {
        out.resize(self.len(), Mat4::IDENTITY);
        for j in 0..self.len() {
            let parent = self.joints[j].parent.map(|p| out[p]).unwrap_or(self.base[j]);
            out[j] = parent * local[j].mat();
        }
    }

    /// Scene-space rest direction of a bone (towards its canonical child).
    pub fn rest_dir(&self, b: Bone) -> Option<Vec3> {
        let j = self.bone(b)?;
        let c = self.bone(b.child()?)?;
        (self.rest_pos[c] - self.rest_pos[j]).try_normalize()
    }
}

/// Maps poses of one skeleton onto another (same canonical bones).
///
/// For a mapped target joint: `G_dst = G_src * G_src_rest^-1 * C * G_dst_rest`
/// in scene space, where `C` turns the target's rest bone direction onto the
/// source's (rest-pose correction: a T-pose clip drives an A-pose rig and
/// vice versa). Unmapped target joints keep their rest local transform. The
/// hips translation is scaled by the ratio of hip heights.
#[derive(Clone, Debug)]
pub struct Retarget {
    /// Source joint of each target joint.
    pub src_of: Vec<Option<usize>>,
    /// Per target joint: `G_src_rest^-1 * C * G_dst_rest`.
    pub off: Vec<Quat>,
    pub hips_src: Option<usize>,
    pub hips_dst: Option<usize>,
    pub scale: f32,
}

impl Retarget {
    pub fn new(src: &Skel, dst: &Skel) -> Self {
        let mut src_of = vec![None; dst.len()];
        let mut corr = [Quat::IDENTITY; NB];
        for b in Bone::ALL {
            let c = match (src.rest_dir(b), dst.rest_dir(b)) {
                (Some(s), Some(d)) => Quat::from_rotation_arc(d, s),
                _ => match b.parent() {
                    // leaves follow their parent's correction
                    Some(p) => corr[p.idx()],
                    None => Quat::IDENTITY,
                },
            };
            corr[b.idx()] = c;
        }
        // hips: only the facing matters; keep its twist (no swing correction)
        corr[Bone::Hips.idx()] = Quat::IDENTITY;
        let mut off = vec![Quat::IDENTITY; dst.len()];
        for j in 0..dst.len() {
            if let Some(b) = dst.bone_of[j] {
                if let Some(s) = src.bone(b) {
                    src_of[j] = Some(s);
                    off[j] = (src.rest_rot[s].inverse() * corr[b.idx()] * dst.rest_rot[j]).normalize();
                }
            }
        }
        let scale = dst.hips_height() / src.hips_height();
        Self { src_of, off, hips_src: src.bone(Bone::Hips), hips_dst: dst.bone(Bone::Hips), scale }
    }

    /// Target local pose for a source local pose. `scratch` holds the
    /// source globals between calls (no allocation once warmed up).
    pub fn apply(&self, src: &Skel, src_local: &[Trs], dst: &Skel, out: &mut Vec<Trs>, scratch: &mut Vec<Mat4>) {
        src.globals(src_local, scratch);
        out.clear();
        out.extend(dst.joints.iter().map(|j| j.rest));
        let mut grot: Vec<Quat> = Vec::with_capacity(dst.len());
        let mut gmat: Vec<Mat4> = Vec::with_capacity(dst.len());
        for j in 0..dst.len() {
            let pm = dst.joints[j].parent.map(|p| gmat[p]).unwrap_or(dst.base[j]);
            let pr = dst.joints[j].parent.map(|p| grot[p]).unwrap_or_else(|| dst.base[j].to_scale_rotation_translation().1);
            if let Some(s) = self.src_of[j] {
                let gs = scratch[s].to_scale_rotation_translation().1;
                let g = (gs * self.off[j]).normalize();
                out[j].r = (pr.inverse() * g).normalize();
            }
            if Some(j) == self.hips_dst {
                if let Some(hs) = self.hips_src {
                    let ps = scratch[hs].w_axis.truncate();
                    let p = dst.rest_pos[j] + (ps - src.rest_pos[hs]) * self.scale;
                    out[j].t = pm.inverse().transform_point3(p);
                }
            }
            let m = pm * out[j].mat();
            grot.push(pr * out[j].r);
            gmat.push(m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixamo_name_variants_map_to_the_same_bone() {
        for n in ["mixamorig:Hips", "mixamorigHips", "Hips", "pelvis"] {
            assert_eq!(bone_of(&normalise(n)), Some(Bone::Hips), "{n}");
        }
        for n in ["mixamorig:LeftForeArm", "mixamorigLeftForeArm", "LeftForeArm", "lowerarm_l"] {
            assert_eq!(bone_of(&normalise(n)), Some(Bone::LForeArm), "{n}");
        }
        assert_eq!(bone_of(&normalise("mixamorig:RightToeBase")), Some(Bone::RToe));
        assert_eq!(bone_of(&normalise("ball_r")), Some(Bone::RToe));
        assert_eq!(bone_of(&normalise("mixamorig:HeadTop_End")), None);
    }

    fn chain(names: &[&str]) -> Skel {
        let joints = names.iter().enumerate().map(|(i, n)| Joint { name: n.to_string(), parent: i.checked_sub(1), rest: Trs { t: Vec3::Y * 0.1, ..Default::default() } }).collect();
        Skel::new(joints, vec![Mat4::IDENTITY; names.len()])
    }

    #[test]
    fn spine_resolves_by_depth_not_name() {
        // Meshy bare rig: Spine02 is the lowest spine joint
        let s = chain(&["Hips", "Spine02", "Spine01", "Spine", "neck", "Head"]);
        assert_eq!(s.bone(Bone::Spine), Some(1));
        assert_eq!(s.bone(Bone::Spine1), Some(2));
        assert_eq!(s.bone(Bone::Spine2), Some(3));
        let m = chain(&["mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2", "mixamorig:Neck", "mixamorig:Head"]);
        assert_eq!(m.bone(Bone::Spine), Some(1));
        assert_eq!(m.bone(Bone::Spine2), Some(3));
        let ue = chain(&["pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head"]);
        assert_eq!(ue.bone(Bone::Spine), Some(1));
        assert_eq!(ue.bone(Bone::Spine1), Some(3));
        assert_eq!(ue.bone(Bone::Spine2), Some(5));
        assert_eq!(ue.bone(Bone::Neck), Some(6));
        assert_eq!(ue.bone(Bone::Head), Some(8));
    }

    /// Two-bone arm rigs: source in a T-pose with odd local axes, target in an
    /// A-pose with identity rest rotations.
    fn arm(t_pose: bool) -> Skel {
        let (dir, r) = if t_pose { (Vec3::X, Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2)) } else { (Vec3::new(0.6, -0.8, 0.0), Quat::IDENTITY) };
        let len = 0.3;
        let joints = vec![
            Joint { name: "Hips".into(), parent: None, rest: Trs { t: Vec3::Y, ..Default::default() } },
            Joint { name: "Spine".into(), parent: Some(0), rest: Trs { t: Vec3::Y * 0.4, ..Default::default() } },
            Joint { name: "Neck".into(), parent: Some(1), rest: Trs { t: Vec3::Y * 0.1, ..Default::default() } },
            Joint { name: "LeftShoulder".into(), parent: Some(1), rest: Trs { t: Vec3::new(0.05, 0.05, 0.0), ..Default::default() } },
            // local frame rotated so the bone runs along local +Y (Mixamo style) or untouched
            Joint { name: "LeftArm".into(), parent: Some(3), rest: Trs { t: Vec3::X * 0.12, r, ..Default::default() } },
            Joint {
                name: "LeftForeArm".into(),
                parent: Some(4),
                rest: Trs { t: if t_pose { Vec3::Y * len } else { dir * len }, ..Default::default() },
            },
            Joint {
                name: "LeftHand".into(),
                parent: Some(5),
                rest: Trs { t: if t_pose { Vec3::Y * len } else { dir * len }, ..Default::default() },
            },
        ];
        Skel::new(joints, vec![Mat4::IDENTITY; 7])
    }

    #[test]
    fn retarget_rest_pose_maps_bone_directions() {
        let src = arm(true);
        let dst = arm(false);
        let rt = Retarget::new(&src, &dst);
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        // source at rest (T-pose): the target's arm must point sideways, not stay in its A-pose
        rt.apply(&src, &src.rest_pose(), &dst, &mut out, &mut scratch);
        let mut g = Vec::new();
        dst.globals(&out, &mut g);
        let (a, f) = (dst.bone(Bone::LArm).unwrap(), dst.bone(Bone::LForeArm).unwrap());
        let d = (g[f].w_axis.truncate() - g[a].w_axis.truncate()).normalize();
        assert!(d.dot(Vec3::X) > 0.999, "arm dir {d}");
        // source arm lowered 90 deg about Z (pointing down): target follows
        let mut pose = src.rest_pose();
        let sa = src.bone(Bone::LArm).unwrap();
        pose[sa].r = Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2) * pose[sa].r;
        rt.apply(&src, &pose, &dst, &mut out, &mut scratch);
        dst.globals(&out, &mut g);
        let d = (g[f].w_axis.truncate() - g[a].w_axis.truncate()).normalize();
        assert!(d.dot(Vec3::NEG_Y) > 0.999, "lowered arm dir {d}");
        // bone lengths are the target's
        let l = (g[f].w_axis.truncate() - g[a].w_axis.truncate()).length();
        assert!((l - 0.3).abs() < 1e-4);
    }
}
