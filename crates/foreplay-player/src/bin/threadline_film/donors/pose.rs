// SPDX-License-Identifier: MPL-2.0

use std::f32::consts::PI;

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_assets::GlbPrimitiveMode;
use foreplay_motion::body::{BodyBone, BodyDriver, BodyNames, BodyPose};
use foreplay_motion::own;
use foreplay_motion::riding::{Astride, Perch};

use image::RgbaImage;

use super::super::camera::FilmFrame;
use super::super::rider::RiderFrame;
use super::{CRANK, DonorAsset, GRIP, Mesh, PEDAL, Vertex, around, encode_srgb};

/// Top of the saddle where he would sit, in the rider's frame.
const SEAT: Vec3 = Vec3::new(0.0, 0.472, -0.33);
/// Half the thickness of a grip (m).
const TUBE: f32 = 0.016;

#[derive(Debug)]
struct SkinPoint {
    position: Vec3,
    normal: Vec3,
    color: [f32; 3],
    uv: [f32; 2],
    joints: [u16; 4],
    weights: [f32; 4],
}

#[allow(missing_debug_implementations)]
pub(super) struct Rider {
    points: Vec<SkinPoint>,
    faces: Vec<u32>,
    pov_faces: Vec<u32>,
    /// The nodes at rest but for the hands, which are closed.
    fists: Vec<Mat4>,
    /// The bone each node hangs on.
    follows: Vec<Option<usize>>,
    joints: Vec<usize>,
    bind: Vec<Mat4>,
    astride: Astride,
    driver: BodyDriver,
}

impl Rider {
    pub(super) fn load(mut asset: DonorAsset) -> Result<(Self, RgbaImage), String> {
        let glb = &asset.glb;
        let node = glb
            .nodes
            .iter()
            .find(|node| node.skin_index.is_some() && node.mesh_index.is_some())
            .ok_or("Andreas GLB has no skinned mesh")?;
        let skin = &glb.skins[node.skin_index.expect("checked skinned node")];
        let mesh = &glb.meshes[node.mesh_index.expect("checked mesh node")];
        let material_id = mesh
            .primitives
            .first()
            .and_then(|primitive| primitive.material_index)
            .ok_or("Andreas mesh lacks its original texture material")?;
        let texture = asset
            .palette
            .get_mut(material_id)
            .and_then(Option::take)
            .ok_or("Andreas mesh lacks an embedded albedo")?;
        let [red, green, blue, _] = glb.materials[material_id].base_color_factor;
        let color = [red, green, blue].map(encode_srgb);
        let joint = |suffix: &str| {
            glb.nodes
                .iter()
                .find(|node| {
                    node.name
                        .as_deref()
                        .is_some_and(|name| name.strip_prefix("mixamorig:") == Some(suffix))
                })
                .map(|node| node.index)
                .ok_or_else(|| format!("expected Andreas Graphene Mixamo joint {suffix}"))
        };
        let nodes = glb.compute_node_world_matrices();
        let children: Vec<Vec<usize>> = glb.nodes.iter().map(|node| node.children.clone()).collect();
        let below = |root: usize| {
            let mut all = vec![root];
            let mut next = 0;
            while let Some(&node) = all.get(next) {
                all.extend_from_slice(&children[node]);
                next += 1;
            }
            all
        };
        let mut bones = Vec::new();
        let mut bone_nodes = Vec::new();
        let mut add = |bones: &mut Vec<BodyBone>, name: String, up: &str, node: usize, tail: Option<usize>| {
            let head = position(&nodes, node);
            bones.push(BodyBone {
                parent: bones.iter().position(|bone| bone.name == up),
                name,
                head,
                tail: tail.map_or(head + Vec3::Z * 0.08, |tail| position(&nodes, tail)),
            });
            bone_nodes.push(node);
        };
        for (name, up, tail) in TRUNK {
            add(&mut bones, name.into(), up, joint(name)?, Some(joint(tail)?));
        }
        for (word, side) in [("Left", ".L"), ("Right", ".R")] {
            for (name, up, tail) in LIMBS {
                let up = if TRUNK.iter().any(|bone| bone.0 == up) {
                    up.to_owned()
                } else {
                    format!("{up}{side}")
                };
                let tail = if tail.is_empty() {
                    None
                } else {
                    Some(joint(&format!("{word}{tail}"))?)
                };
                let node = joint(&format!("{word}{name}"))?;
                add(&mut bones, format!("{name}{side}"), &up, node, tail);
            }
        }
        // Later bones hang on earlier ones, so the last to claim a node wins.
        let mut follows = vec![None; nodes.len()];
        for (bone, &node) in bone_nodes.iter().enumerate() {
            for node in below(node) {
                follows[node] = Some(bone);
            }
        }
        let mut fists = nodes.clone();
        for word in ["Left", "Right"] {
            for finger in ["Index", "Middle", "Ring", "Pinky", "Thumb"] {
                for (index, angle) in FINGERS.into_iter().enumerate() {
                    let name = |index: usize| joint(&format!("{word}Hand{finger}{index}"));
                    let (at, next) = (name(index + 1)?, name(index + 2)?);
                    let (axis, angle) = if finger == "Thumb" {
                        let across = (position(&nodes, joint(&format!("{word}HandMiddle1"))?)
                            - position(&nodes, joint(&format!("{word}Hand"))?))
                        .normalize();
                        // Down round the grip, then on towards the fingertips.
                        let axis = if index == 0 {
                            Vec3::Z.cross(Vec3::NEG_Y)
                        } else {
                            Vec3::NEG_Y.cross(across)
                        };
                        (axis, THUMB[index])
                    } else {
                        let along = position(&nodes, next) - position(&nodes, at);
                        (along.cross(Vec3::NEG_Y), angle)
                    };
                    let curl = Quat::from_axis_angle(axis.normalize(), angle);
                    let turn = around(position(&fists, at), curl);
                    for node in below(at) {
                        fists[node] = turn * fists[node];
                    }
                }
            }
        }
        let bind = skin.inverse_bind_mat4s();
        let at_rest: Vec<Mat4> = skin
            .joints
            .iter()
            .zip(&bind)
            .map(|(joint, bind)| nodes[*joint] * *bind)
            .collect();
        let mut arm_nodes = vec![false; nodes.len()];
        for name in ["LeftArm", "RightArm"] {
            for node in below(joint(name)?) {
                arm_nodes[node] = true;
            }
        }
        let wrist = position(&nodes, joint("LeftHand")?);
        let knuckle = position(&nodes, joint("LeftHandMiddle1")?);
        let feet = [joint("LeftFoot")?, joint("RightFoot")?].map(|foot| position(&nodes, foot));
        let slots = skin.joints.clone();
        let mut points: Vec<SkinPoint> = Vec::new();
        let mut faces: Vec<u32> = Vec::new();
        let mut pov_faces = Vec::new();
        let mut arm_weights = Vec::new();
        for primitive in &mesh.primitives {
            if primitive.mode != GlbPrimitiveMode::Triangles
                || primitive.joints_0.len() != primitive.positions.len()
                || primitive.weights_0.len() != primitive.positions.len()
                || primitive.uvs.len() != primitive.positions.len()
                || primitive.material_index != Some(material_id)
            {
                return Err("Andreas skinned mesh has unsupported layout".into());
            }
            let start = points.len() as u32;
            for (index, position) in primitive.positions.iter().enumerate() {
                let joints = primitive.joints_0[index];
                let weights = primitive.weights_0[index];
                if joints
                    .iter()
                    .any(|&index| usize::from(index) >= slots.len())
                {
                    return Err("Andreas skin contains an invalid joint reference".into());
                }
                let weight = joints
                    .iter()
                    .zip(weights)
                    .filter(|(index, _)| arm_nodes[slots[usize::from(**index)]])
                    .map(|(_, weight)| weight)
                    .sum::<f32>();
                arm_weights.push(weight);
                points.push(SkinPoint {
                    position: Vec3::from_array(*position),
                    normal: Vec3::from_array(
                        primitive
                            .normals
                            .get(index)
                            .copied()
                            .unwrap_or([0.0, 1.0, 0.0]),
                    ),
                    color,
                    uv: primitive.uvs[index],
                    joints,
                    weights,
                });
            }
            if let Some(indices) = &primitive.indices {
                faces
                    .extend(indices.iter().map(|index| start + index));
            } else {
                faces.extend(start..points.len() as u32);
            }
        }
        for face in faces.chunks_exact(3) {
            if face
                .iter()
                .any(|&vertex| vertex as usize >= points.len())
            {
                return Err("Andreas skin contains an invalid triangle".into());
            }
            if face
                .iter()
                .all(|&vertex| arm_weights[vertex as usize] >= 0.62)
            {
                pov_faces.extend_from_slice(face);
            }
        }
        if faces.is_empty() || pov_faces.is_empty() {
            return Err("Andreas body lacks faces or arm geometry for the film".into());
        }
        // Read off the skin at rest, which is what is seen.
        let skin: Vec<Vec3> = points
            .iter()
            .map(|point| {
                point
                    .joints
                    .iter()
                    .zip(point.weights)
                    .map(|(&joint, weight)| {
                        at_rest[usize::from(joint)].transform_point3(point.position) * weight
                    })
                    .sum()
            })
            .collect();
        for (word, foot) in [(".L", feet[0]), (".R", feet[1])] {
            let shoe = shoe(&skin, foot).ok_or("Andreas has no shoes to stand in")?;
            let name = format!("Foot{word}");
            let bone = bones.iter_mut().find(|bone| bone.name == name);
            let bone = bone.ok_or("Andreas lost a foot")?;
            // The driver lines this up with a foot that points straight ahead.
            bone.tail = foot + Quat::from_rotation_y(shoe.yaw) * own_toe();
            let parent = bones.iter().position(|bone| bone.name == name);
            bones.push(BodyBone {
                name: format!("Heel{word}"),
                parent,
                head: foot,
                tail: shoe.heel,
            });
            let toes = bones
                .iter_mut()
                .find(|bone| bone.name == format!("ToeBase{word}"))
                .ok_or("Andreas lost his toes")?;
            // The joint of the scan lies beside the shoe; roll about its middle.
            toes.head = shoe.ball.with_y(toes.head.y);
        }
        let scale = BodyDriver::new(&own::skeleton(), &MIXAMO, bones.clone())
            .ok_or("Andreas's skeleton lacks a joint Instinct needs")?
            .leg_ratio;
        let fist = palm(&skin, wrist, knuckle).ok_or("Andreas has no palm")?;
        let astride = Astride::new(scale).with_fist(fist);
        let driver = BodyDriver::new(astride.skeleton(), &MIXAMO, bones)
            .ok_or("Andreas's skeleton lacks a joint Instinct needs")?;
        eprintln!("Andreas on Instinct: legs {scale:.2} of its own, fist {fist:.3}");
        let rider = Self {
            points,
            faces,
            pov_faces,
            fists,
            follows,
            joints: slots,
            bind,
            astride,
            driver,
        };
        Ok((rider, texture))
    }

    pub(super) fn triangles(&self) -> usize {
        self.faces.len() / 3
    }

    pub(super) fn posed(
        &self,
        pov: bool,
        frame: &FilmFrame,
        feet: &Feet,
        steering: Mat4,
        bike: Mat4,
        output: &mut Mesh,
    ) {
        // The bike model runs along -Z, the body faces +Z.
        let backward = Mat4::from_rotation_y(PI);
        let rider = &frame.rider;
        let grips = [1.0, -1.0].map(|side| {
            let grip = steering.transform_point3(Vec3::new(-side * GRIP.x, GRIP.y, GRIP.z));
            backward.transform_point3(grip)
        });
        let outward = [1.0, -1.0].map(|side| {
            let way = steering.transform_vector3(Vec3::new(-side, 0.0, 0.10));
            backward.transform_vector3(way).normalize()
        });
        let fast = ((frame.speed - 2.0) / 10.0).clamp(0.0, 1.0);
        let perch = Perch {
            seat: SEAT,
            grips,
            outward,
            feet: feet.soles,
            toes_down: feet.toes_down,
            standing: 1.0,
            crouch: rider.crouch,
            tuck: 0.35 * fast,
            lean: frame.lean + rider.rock,
            look: rider.look,
            sway: rider.sway,
            ..Perch::default()
        };
        let mut pose = BodyPose::default();
        self.driver
            .copy(&self.astride.pose(&perch), 1.0, &mut pose);
        let nodes = self.placed(&pose);

        let body = bike * backward;
        let skin = self
            .joints
            .iter()
            .zip(&self.bind)
            .map(|(joint, bind)| body * nodes[*joint] * *bind)
            .collect::<Vec<_>>();
        let start = output.vertices.len() as u32;
        for point in &self.points {
            let mut position = Vec3::ZERO;
            let mut normal = Vec3::ZERO;
            for (&joint, weight) in point.joints.iter().zip(point.weights) {
                if weight > 0.0 {
                    let transform = skin[usize::from(joint)];
                    position += transform.transform_point3(point.position) * weight;
                    normal += transform.transform_vector3(point.normal) * weight;
                }
            }
            let mut vertex = Vertex::new(position, normal.normalize_or_zero(), point.color, 18.0);
            vertex.uv = point.uv;
            output.vertices.push(vertex);
        }
        let faces = if pov { &self.pov_faces } else { &self.faces };
        output
            .indices
            .extend(faces.iter().map(|index| start + index));
    }

    /// Every node where its bone took it, the fists closed.
    fn placed(&self, pose: &BodyPose) -> Vec<Mat4> {
        self.fists
            .iter()
            .zip(&self.follows)
            .map(|(rest, bone)| {
                let bone = bone.unwrap_or(0);
                let from = self.driver.bones[bone].head;
                Mat4::from_rotation_translation(pose.world[bone], pose.pos[bone])
                    * Mat4::from_translation(-from)
                    * *rest
            })
            .collect()
    }
}

/// How far the three joints of a finger, and those of the thumb, close round a
/// grip (rad).
const FINGERS: [f32; 3] = [1.15, 1.35, 0.75];
const THUMB: [f32; 3] = [0.75, 0.55, 0.55];

/// From the ankle to the ball of Instinct's own foot.
fn own_toe() -> Vec3 {
    let skeleton = own::skeleton();
    let toe = skeleton.find(&["LeftToeBase"]);
    toe.map_or(Vec3::Z, |toe| skeleton.offsets[toe])
}

struct Shoe {
    heel: Vec3,
    ball: Vec3,
    yaw: f32,
}

/// Which way a shoe points, and the ends of its sole.
fn shoe(skin: &[Vec3], ankle: Vec3) -> Option<Shoe> {
    let near: Vec<Vec3> = skin
        .iter()
        .copied()
        .filter(|p| p.y < 0.07 && p.x * ankle.x > 0.0)
        .collect();
    let span = |way: Vec3| {
        let along = near.iter().map(|p| p.dot(way));
        along.fold((f32::MAX, f32::MIN), |(low, high), v| (low.min(v), high.max(v)))
    };
    // A shoe is narrowest seen along its own length.
    let width = |yaw: f32| {
        let (low, high) = span(Quat::from_rotation_y(yaw) * Vec3::X);
        high - low
    };
    let yaw = (-50..=50)
        .map(|step| step as f32 * 0.016)
        .min_by(|a, b| width(*a).total_cmp(&width(*b)))?;
    let turn = Quat::from_rotation_y(yaw);
    let (left, right) = span(turn * Vec3::X);
    let (heel, toe) = span(turn * Vec3::Z);
    if near.is_empty() || !(0.15..0.45).contains(&(toe - heel)) {
        return None;
    }
    let along = |share: f32| {
        turn * Vec3::new(0.5 * (left + right), 0.0, heel + share * (toe - heel))
    };
    Some(Shoe {
        heel: along(0.05),
        ball: along(0.70),
        yaw,
    })
}

/// Where a closed left hand has its grip, from the wrist: along the hand,
/// under the palm, towards the thumb.
fn palm(skin: &[Vec3], wrist: Vec3, knuckle: Vec3) -> Option<Vec3> {
    let near = skin
        .iter()
        .filter(|p| (-0.004..0.020).contains(&(p.x - knuckle.x)) && p.distance(knuckle) < 0.09);
    let (low, high) = near.fold((Vec3::MAX, Vec3::MIN), |(low, high), p| {
        (low.min(*p), high.max(*p))
    });
    (low.x < high.x).then(|| {
        Vec3::new(
            knuckle.x - wrist.x + 0.004,
            wrist.y - low.y + TUBE - 0.004,
            0.5 * (low.z + high.z) - wrist.z,
        )
    })
}

/// Where the feet go with the cranks, left and right, in the rider's frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct Feet {
    pub soles: [Vec3; 2],
    pub toes_down: [f32; 2],
}

pub(super) fn feet(rider: &RiderFrame) -> Feet {
    let (down, ahead) = rider.crank.sin_cos();
    let mut feet = Feet {
        soles: [Vec3::ZERO; 2],
        toes_down: [0.0; 2],
    };
    for (index, side) in [1.0f32, -1.0].into_iter().enumerate() {
        // The front heel drops when he coasts; behind the stroke heels rise.
        let coasting = 0.06 - 0.12 * side * ahead - 0.10 * side * down;
        let pedalling = 0.16 - 0.22 * side * ahead + 0.10 * side * down;
        let tip = coasting + (pedalling - coasting) * rider.effort;
        let axle = Vec3::new(
            side * PEDAL.x,
            CRANK.y - side * down * PEDAL.z,
            side * ahead * PEDAL.z - CRANK.z,
        );
        feet.soles[index] = axle + Quat::from_rotation_x(tip) * Vec3::Y * PEDAL.y;
        feet.toes_down[index] = tip;
    }
    feet
}

/// Mixamo's skeleton on Instinct's.
const MIXAMO: BodyNames<'static> = BodyNames {
    spine: &[
        ("Hips", "Hips", "Hips", 0.0),
        ("Spine", "Spine1", "Spine1", 0.0),
        ("Spine1", "Spine2", "Spine2", 0.0),
        ("Spine2", "Chest", "Chest", 0.0),
        ("Neck", "Neck1", "Neck2", 0.5),
        ("Head", "Head", "Head", 0.0),
    ],
    limbs: &[
        ("Shoulder", "Shoulder", ""),
        ("Arm", "Arm", "ForeArm"),
        ("ForeArm", "ForeArm", "Hand"),
        ("Hand", "Hand", ""),
        ("UpLeg", "Leg", "Shin"),
        ("Leg", "Shin", "Foot"),
        ("Foot", "Foot", "ToeBase"),
        ("ToeBase", "ToeBase", ""),
    ],
    leg: ["UpLeg", "Leg", "Foot", "ToeBase", "Heel"],
    arm: ["Arm", "ForeArm", "", "Hand"],
    // The hand bone runs to this joint already, so it rests in line.
    knuckle: "",
    sides: [".L", ".R"],
};

/// The joints of the skin that the body drives, parents first, each with the
/// joint its bone runs to.
const TRUNK: [(&str, &str, &str); 6] = [
    ("Hips", "", "Spine"),
    ("Spine", "Hips", "Spine1"),
    ("Spine1", "Spine", "Spine2"),
    ("Spine2", "Spine1", "Neck"),
    ("Neck", "Spine2", "Head"),
    ("Head", "Neck", "HeadTop_End"),
];
const LIMBS: [(&str, &str, &str); 8] = [
    ("Shoulder", "Spine2", "Arm"),
    ("Arm", "Shoulder", "ForeArm"),
    ("ForeArm", "Arm", "Hand"),
    ("Hand", "ForeArm", "HandMiddle1"),
    ("UpLeg", "Hips", "Leg"),
    ("Leg", "UpLeg", "Foot"),
    ("Foot", "Leg", "ToeBase"),
    ("ToeBase", "Foot", ""),
];

fn position(nodes: &[Mat4], joint: usize) -> Vec3 {
    nodes[joint].w_axis.truncate()
}
