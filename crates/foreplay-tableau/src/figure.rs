// SPDX-License-Identifier: MPL-2.0
//! People in a pose: where hands and feet are is given, the joints between follow.

use bevy_math::{Mat3, Vec3, vec3};
use foreplay_anatomy::pose::Side;
use foreplay_anatomy::pose::{Affine, PoseSpec, bone_index};
use foreplay_people::{Person, PersonError, motion::curl_hand};

/// A hand: where the wrist is and how the hand is turned. All in the frame of the figure:
/// x to its left, y up from the floor, z forwards, metres for someone 1.75 m tall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hand {
    /// The wrist.
    pub at: Vec3,
    /// Where the elbow points.
    pub elbow: Vec3,
    /// Where the fingers point.
    pub fingers: Vec3,
    /// Where the palm looks.
    pub palm: Vec3,
    /// 0 flat, 1 a fist.
    pub curl: f32,
}

/// A foot: the ankle, the toes, the knee.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Foot {
    /// The ankle.
    pub at: Vec3,
    /// Where the toes point.
    pub toes: Vec3,
    /// Where the knee points.
    pub knee: Vec3,
    /// Up from the sole.
    pub up: Vec3,
}

/// How someone stands, kneels, bends or lies. Left limbs come first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stance {
    /// The middle of the hips.
    pub hips: Vec3,
    /// Hips: pitch forwards, turn to the left, roll to the left. Degrees.
    pub tilt: Vec3,
    /// The same for the whole back.
    pub bend: Vec3,
    /// The same for the neck and head.
    pub head: Vec3,
    /// Hands.
    pub hands: [Hand; 2],
    /// Feet.
    pub feet: [Foot; 2],
}

const LEFT_RIGHT: [f32; 2] = [1.0, -1.0];

impl Default for Stance {
    /// Standing, arms held a little away from the body: how clothes are put on.
    fn default() -> Self {
        Self {
            hips: vec3(0.0, 0.93, 0.0),
            tilt: Vec3::ZERO,
            bend: Vec3::ZERO,
            head: Vec3::ZERO,
            hands: LEFT_RIGHT.map(|s| Hand { at: vec3(0.55 * s, 1.05, 0.02), elbow: vec3(0.3 * s, 0.2, -1.0), fingers: vec3(0.75 * s, -0.65, 0.0), palm: vec3(-0.65 * s, -0.75, 0.0), curl: 0.25 }),
            feet: LEFT_RIGHT.map(|s| Foot { at: vec3(0.13 * s, 0.075, -0.03), toes: vec3(0.15 * s, 0.0, 1.0), knee: vec3(0.1 * s, 0.0, 1.0), up: Vec3::Y }),
        }
    }
}

fn dir(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a.normalize_or(Vec3::Y).lerp(b.normalize_or(Vec3::Y), t).normalize_or(a)
}

impl Stance {
    /// On the way from one stance to another.
    #[must_use]
    pub fn towards(&self, o: &Self, t: f32) -> Self {
        let two = |f: &dyn Fn(usize) -> Hand| [f(0), f(1)];
        Self {
            hips: self.hips.lerp(o.hips, t),
            tilt: self.tilt.lerp(o.tilt, t),
            bend: self.bend.lerp(o.bend, t),
            head: self.head.lerp(o.head, t),
            hands: two(&|i| {
                let (a, b) = (&self.hands[i], &o.hands[i]);
                Hand { at: a.at.lerp(b.at, t), elbow: dir(a.elbow, b.elbow, t), fingers: dir(a.fingers, b.fingers, t), palm: dir(a.palm, b.palm, t), curl: a.curl + (b.curl - a.curl) * t }
            }),
            feet: [0, 1].map(|i| {
                let (a, b) = (&self.feet[i], &o.feet[i]);
                Foot { at: a.at.lerp(b.at, t), toes: dir(a.toes, b.toes, t), knee: dir(a.knee, b.knee, t), up: dir(a.up, b.up, t) }
            }),
        }
    }
}

/// Joints of a posed body, by name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Joints {
    /// Base of the neck, top of the head.
    pub neck: Vec3,
    pub crown: Vec3,
    /// Middle of the chest and of the waist.
    pub chest: Vec3,
    pub waist: Vec3,
    pub hips: Vec3,
    pub shoulder: [Vec3; 2],
    pub elbow: [Vec3; 2],
    pub wrist: [Vec3; 2],
    pub hip: [Vec3; 2],
    pub knee: [Vec3; 2],
    pub ankle: [Vec3; 2],
}

fn turn(m: &Affine) -> Mat3 {
    Mat3::from_cols(vec3(m[0][0], m[1][0], m[2][0]), vec3(m[0][1], m[1][1], m[2][1]), vec3(m[0][2], m[1][2], m[2][2]))
}

/// A point carried along by a bone.
#[must_use]
pub fn carried(m: &Affine, p: Vec3) -> Vec3 {
    turn(m) * p + vec3(m[0][3], m[1][3], m[2][3])
}

/// Frame of a limb: along it, the side its joint turns about, and what is square to both.
fn frame(along: Vec3, side: Vec3) -> Mat3 {
    let a = along.normalize_or(Vec3::Y);
    let s = (side - a * a.dot(side)).normalize_or(a.any_orthonormal_vector());
    Mat3::from_cols(a, s, a.cross(s))
}

struct Rig<'a> {
    who: &'a Person,
    pose: PoseSpec,
}

impl Rig<'_> {
    fn bone(&self, name: &str) -> usize {
        bone_index(&self.who.anatomy, name).unwrap_or_else(|| panic!("no bone {name}"))
    }
    fn head(&self, name: &str) -> Vec3 {
        let h = self.who.anatomy.bones()[self.bone(name)].head;
        vec3(h[0], h[1], h[2])
    }
    fn mats(&self) -> Result<Vec<Affine>, PersonError> {
        self.who.bone_matrices(&self.pose)
    }
    fn spin(&mut self, bone: &str, r: Mat3) {
        let (axis, angle) = bevy_math::Quat::from_mat3(&r).normalize().to_axis_angle();
        self.pose.rotate(bone, axis.to_array(), angle.to_degrees());
    }
    /// Turns `bones` (children of one parent, not yet turned) so that what lay along `rest` lies
    /// along `now`.
    fn aim(&mut self, bones: &[String], rest: Mat3, now: Mat3) -> Result<(), PersonError> {
        let parent = self.who.anatomy.bones()[self.bone(&bones[0])].parent as usize;
        let up = turn(&self.mats()?[parent]);
        let r = up.transpose() * now * rest.transpose();
        for b in bones {
            self.spin(b, r);
        }
        Ok(())
    }
}

/// Where the middle joint of a two-part limb lies: `a` from the root, `b` from the end, bent
/// towards `hint`.
fn middle(root: Vec3, end: Vec3, a: f32, b: f32, hint: Vec3) -> (Vec3, Vec3) {
    let d = end - root;
    let l = d.length().clamp((a - b).abs() + 1e-3, (a + b) * 0.998);
    let along = d.normalize_or(Vec3::NEG_Y);
    let x = (a * a - b * b + l * l) / (2.0 * l);
    let h = (a * a - x * x).max(0.0).sqrt();
    let out = (hint - along * along.dot(hint)).normalize_or(along.any_orthonormal_vector());
    (root + along * x + out * h, root + along * l)
}

/// The skin of someone in a stance, in the figure's frame, with the bones that carry it.
///
/// # Errors
/// If the skeleton lacks a bone.
pub fn pose(who: &Person, s: &Stance) -> Result<(Vec<Affine>, Joints), PersonError> {
    let mut rig = Rig { who, pose: PoseSpec::rest() };
    let k = who.height_m / 1.75;
    let euler = |v: Vec3| Mat3::from_rotation_y(v.y.to_radians()) * Mat3::from_rotation_x(v.x.to_radians()) * Mat3::from_rotation_z(-v.z.to_radians());
    let rest_hips = (rig.head("femur.L") + rig.head("femur.R")) * 0.5;
    rig.spin("root", euler(s.tilt));
    // the root turns about its own head; bring the hips to their place afterwards
    let m = rig.mats()?;
    let now = carried(&m[rig.bone("root")], rest_hips);
    rig.pose.root_translation = (s.hips * k - now).to_array();
    for i in 1..=5 {
        rig.spin(&format!("lumbar_{i}"), euler(s.bend * 0.10));
    }
    for i in 1..=12 {
        rig.spin(&format!("thoracic_{i}"), euler(s.bend * (0.5 / 12.0)));
    }
    // scans carry the head forward: bring it back over the shoulders
    let look = s.head + vec3(0.0, 0.0, 0.0);
    rig.spin("cervical_7", euler(look * 0.15 + vec3(-7.0, 0.0, 0.0)));
    for i in [5, 3] {
        rig.spin(&format!("cervical_{i}"), euler(look * 0.2));
    }
    rig.spin("cervical_2", euler(look * 0.2 + vec3(7.0, 0.0, 0.0)));
    rig.spin("skull", euler(look * 0.25));
    for (i, side) in ["L", "R"].into_iter().enumerate() {
        let e = LEFT_RIGHT[i];
        let n = |b: &str| format!("{b}.{side}");
        // legs
        let f = &s.feet[i];
        let m = rig.mats()?;
        let (hip, knee, ankle) = (rig.head(&n("femur")), rig.head(&n("tibia")), rig.head(&n("talus")));
        let (a, b) = (hip.distance(knee), knee.distance(ankle));
        let root = carried(&m[rig.bone(&n("ilium"))], hip);
        let (mid, end) = middle(root, f.at * k, a, b, f.knee);
        let hinge = (mid - root).cross(end - mid).normalize_or(f.knee.cross(Vec3::Y).normalize_or(Vec3::X));
        // the knee bends backwards, about +x
        let hinge = if hinge.dot((end - root).cross(f.knee)) > 0.0 { -hinge } else { hinge };
        rig.aim(&[n("femur")], frame(knee - hip, Vec3::X), frame(mid - root, hinge))?;
        rig.aim(&[n("tibia")], frame(ankle - knee, Vec3::X), frame(end - mid, hinge))?;
        rig.aim(&[n("patella")], Mat3::IDENTITY, turn(&rig.mats()?[rig.bone(&n("femur"))]))?;
        rig.aim(&[n("talus")], frame(Vec3::Z, Vec3::Y), frame(f.toes, f.up))?;
        // arms: a raised arm takes its shoulder along
        let h = &s.hands[i];
        let m = rig.mats()?;
        let (sh, el, wr) = (rig.head(&n("humerus")), rig.head(&n("ulna")), rig.head(&n("carpal_proximal")));
        let chest = turn(&m[rig.bone("thoracic_4")]);
        let root = carried(&m[rig.bone(&n("scapula"))], sh);
        let to = chest.transpose() * (h.at * k - root);
        let raise = (to.y / to.length().max(1e-3) + 0.35).clamp(0.0, 1.3) * 22.0;
        let fore = (to.z / to.length().max(1e-3)).clamp(-0.5, 1.0) * 14.0;
        rig.spin(&n("clavicle"), Mat3::from_rotation_z((raise * e).to_radians()) * Mat3::from_rotation_y((-fore * e).to_radians()));
        let m = rig.mats()?;
        let root = carried(&m[rig.bone(&n("scapula"))], sh);
        let (a, b) = (sh.distance(el), el.distance(wr));
        let (mid, end) = middle(root, h.at * k, a, b, h.elbow);
        // the elbow bends forwards, about -y on the left and +y on the right
        let hinge = (mid - root).cross(end - mid).normalize_or((end - root).cross(h.elbow).normalize_or(Vec3::Y));
        let hinge = if hinge.dot((end - root).cross(h.elbow)) > 0.0 { -hinge } else { hinge };
        let rest_side = vec3(0.0, -e, 0.0);
        rig.aim(&[n("humerus")], frame(el - sh, rest_side), frame(mid - root, hinge))?;
        let along = end - mid;
        // the forearm turns half of the way with the hand
        let palm_rest = Vec3::NEG_Y;
        let straight = frame(along, hinge) * frame(wr - el, rest_side).transpose() * palm_rest;
        let flat = |v: Vec3| (v - along.normalize() * along.normalize().dot(v)).normalize_or(straight);
        let (p, q) = (flat(straight), flat(h.palm));
        let twist = p.cross(q).dot(along.normalize()).atan2(p.dot(q));
        let half = Mat3::from_axis_angle(along.normalize(), twist * 0.62);
        rig.aim(&[n("ulna")], frame(wr - el, rest_side), frame(along, Mat3::from_axis_angle(along.normalize(), twist * 0.25) * hinge))?;
        rig.aim(&[n("radius")], frame(wr - el, rest_side), frame(along, half * hinge))?;
        rig.aim(&[n("carpal_proximal")], frame(Vec3::X * e, palm_rest), frame(h.fingers, h.palm))?;
        curl_hand(&mut rig.pose, if i == 0 { Side::Left } else { Side::Right }, h.curl);
    }
    let m = rig.mats()?;
    let at = |bone: &str, p: Vec3| carried(&m[rig.bone(bone)], p);
    let two = |bone: &str| {
        ["L", "R"].map(|s| {
            let b = format!("{bone}.{s}");
            at(&b, rig.head(&b))
        })
    };
    let skull = rig.head("skull");
    let hip = two("femur");
    let joints = Joints {
        neck: at("cervical_7", rig.head("cervical_7")),
        crown: at("skull", vec3(0.0, who.rest_height(), skull.z)),
        chest: at("thoracic_7", rig.head("thoracic_7")),
        waist: at("lumbar_3", rig.head("lumbar_3")),
        hips: (hip[0] + hip[1]) * 0.5,
        shoulder: two("humerus"),
        elbow: two("ulna"),
        wrist: two("carpal_proximal"),
        hip,
        knee: two("tibia"),
        ankle: two("talus"),
    };
    Ok((m, joints))
}
