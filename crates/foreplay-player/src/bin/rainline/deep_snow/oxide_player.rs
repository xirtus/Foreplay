// SPDX-License-Identifier: MPL-2.0
//! Rainline's local Oxide Andreas Xirtus mount and snow-contact skinning.
//! The asset stays in its existing local mount. No character simulation is added.

use crate::{Mesh, Vertex};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_player::character_motion::{
    CharacterHyperMotion, MOTION_JOINTS, MotionRig, MotionRotations, find_oxide_motion_directory,
};
use std::{
    io::Cursor,
    path::{Path, PathBuf},
};

const OXIDE_EXPORT: &str =
    "Projects/Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb";
const SURFACE: u32 = 74; // Rainline matte apparel

#[derive(Clone, Copy)]
pub(super) struct SnowPose {
    pub pelvis: Vec3,
    pub direction: Vec2,
    pub ankles: [Vec3; 2],
    pub foot_forward: [Vec3; 2],
    pub foot_up: [Vec3; 2],
}

#[derive(Clone, Copy)]
struct Bone {
    rest: Vec3,
    parent: Option<usize>,
}

#[derive(Clone, Copy)]
struct SkinPoint {
    vertex: Vertex,
    joints: [u16; 4],
    weights: [f32; 4],
}

#[derive(Clone, Copy)]
struct Limb {
    upper: usize,
    lower: usize,
    end: usize,
}

#[derive(Clone, Copy)]
struct Transform {
    rotation: Quat,
    offset: Vec3,
}

impl Transform {
    fn pivot(rest: Vec3, current: Vec3, rotation: Quat) -> Self {
        Self {
            rotation,
            offset: current - rotation * rest,
        }
    }

    fn point(self, rest: Vec3) -> Vec3 {
        self.rotation * rest + self.offset
    }
}

pub(super) struct Andreas {
    bones: Vec<Bone>,
    motion_rig: Option<MotionRig>,
    pelvis: usize,
    spine: usize,
    legs: [Limb; 2],
    arms: [Limb; 2],
    points: Vec<SkinPoint>,
    indices: Vec<u32>,
}

pub(super) struct LocomotionPlayer {
    motion: CharacterHyperMotion,
    phase: f32,
    time: f32,
    speed: f32,
}

impl LocomotionPlayer {
    pub(super) fn load() -> Option<Self> {
        let directory = find_oxide_motion_directory()?;
        Some(Self {
            motion: CharacterHyperMotion::load(&directory)?,
            phase: 0.0,
            time: 0.0,
            speed: 0.0,
        })
    }

    pub(super) fn advance(&mut self, speed_mps: f32, dt: f32) {
        if !speed_mps.is_finite() || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.time += dt;
        self.speed += (speed_mps - self.speed) * (1.0 - (-dt * 12.0).exp());
        if self.speed > 0.02 {
            let stride_m = self.motion.walk_travel_m().max(0.1);
            self.phase = (self.phase + dt * self.speed / stride_m).fract();
        }
    }

    pub(super) fn sample(&mut self, rig: &MotionRig) -> Option<MotionRotations> {
        self.motion.sample(rig, self.speed, self.phase, self.time)
    }

    pub(super) fn reset(&mut self) {
        self.phase = 0.0;
        self.time = 0.0;
        self.speed = 0.0;
    }
}

impl Andreas {
    pub(super) fn load() -> Result<Option<Self>, String> {
        let path = if let Some(path) = std::env::var_os("OXIDE_ANDREAS_GLB") {
            Some(PathBuf::from(path))
        } else {
            let relative = Path::new("port_mounts/oxide/characters/andreas-floral.glb");
            [
                std::env::var_os("OXIDE_CHARACTER_DIR")
                    .map(|root| PathBuf::from(root).join("andreas-floral.glb")),
                Some(relative.to_owned()),
                Some(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../..")
                        .join(relative),
                ),
                std::env::var_os("HOME").map(|home| PathBuf::from(home).join(OXIDE_EXPORT)),
            ]
            .into_iter()
            .flatten()
            .find(|path| path.is_file())
        };
        let Some(path) = path else { return Ok(None) };
        let result = Self::load_path(&path)
            .map_err(|error| format!("Oxide Andreas {}: {error}", path.display()))?;
        Ok(Some(result))
    }

    fn load_path(path: &Path) -> Result<Self, String> {
        let metadata = path.metadata().map_err(|error| error.to_string())?;
        if !metadata.is_file() || metadata.len() > 96 * 1024 * 1024 {
            return Err("expected a mounted embedded GLB under 96 MiB".into());
        }
        let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
        let parsed = foreplay_assets::parse_gltf_from_slice_checked(&bytes)
            .map_err(|error| error.to_string())?;
        let blob = parsed
            .blob
            .as_deref()
            .ok_or("missing embedded binary buffer")?;
        let buffer = |buffer: gltf::Buffer<'_>| (buffer.index() == 0).then_some(blob);
        let node = parsed
            .nodes()
            .find(|node| node.skin().is_some() && node.mesh().is_some())
            .ok_or("missing skinned player mesh")?;
        let skin = node.skin().ok_or("missing player skin")?;
        let joints: Vec<_> = skin.joints().collect();
        let inverse_binds: Vec<_> = skin
            .reader(buffer)
            .read_inverse_bind_matrices()
            .ok_or("missing inverse bind matrices")?
            .map(|matrix| Mat4::from_cols_array_2d(&matrix))
            .collect();
        if !(24..=64).contains(&joints.len()) || joints.len() != inverse_binds.len() {
            return Err("unsupported Oxide player skin layout".into());
        }
        let bind: Vec<_> = inverse_binds.iter().map(Mat4::inverse).collect();
        let bones: Vec<_> = joints
            .iter()
            .zip(&bind)
            .enumerate()
            .map(|(index, (joint, inverse))| {
                let parent = joints.iter().position(|parent| {
                    parent
                        .children()
                        .any(|child| child.index() == joint.index())
                });
                let rest = inverse.transform_point3(Vec3::ZERO);
                if !rest.is_finite() || parent.is_some_and(|parent| parent >= index) {
                    return Err("expected finite parent-first Oxide skeleton");
                }
                Ok(Bone { rest, parent })
            })
            .collect::<Result<_, _>>()?;
        let motion_rig = if joints.len() == MOTION_JOINTS {
            let names = joints
                .iter()
                .map(|joint| {
                    let name = joint.name().unwrap_or_default();
                    match name.strip_prefix("mixamorig:") {
                        Some("Spine") => "Spine02",
                        Some("Spine1") => "Spine01",
                        Some("Spine2") => "Spine",
                        other => other.unwrap_or(name),
                    }
                    .to_owned()
                })
                .collect();
            let rig = MotionRig {
                names,
                parents: bones
                    .iter()
                    .map(|bone| bone.parent.map_or(-1, |parent| parent as i32))
                    .collect(),
                inv_binds: inverse_binds,
            };
            rig.validate()?;
            Some(rig)
        } else {
            None
        };
        let lookup = |name: &'static str| {
            joints.iter().position(|joint| matches!(joint.name(), Some(found) if found == name || found.strip_prefix("mixamorig:") == Some(name))).ok_or("missing Oxide player joint")
        };
        let limb = |[upper, lower, end]: [&'static str; 3]| -> Result<Limb, &'static str> {
            Ok(Limb {
                upper: lookup(upper)?,
                lower: lookup(lower)?,
                end: lookup(end)?,
            })
        };
        let pelvis = lookup("Hips")?;
        let spine = lookup("Spine")?;
        // The mounted model faces +Z. Its anatomical left is world +X at rest.
        let legs = [
            limb(["RightUpLeg", "RightLeg", "RightFoot"])?,
            limb(["LeftUpLeg", "LeftLeg", "LeftFoot"])?,
        ];
        let arms = [
            limb(["RightArm", "RightForeArm", "RightHand"])?,
            limb(["LeftArm", "LeftForeArm", "LeftHand"])?,
        ];
        if legs.into_iter().chain(arms).any(|limb| {
            bones[limb.lower].parent != Some(limb.upper)
                || bones[limb.end].parent != Some(limb.lower)
                || bones[limb.lower].rest.distance(bones[limb.upper].rest) < 0.02
                || bones[limb.end].rest.distance(bones[limb.lower].rest) < 0.02
        }) {
            return Err("expected articulated metre-scale Oxide limbs".into());
        }
        let mesh = node.mesh().ok_or("missing Oxide mesh")?;
        if mesh.primitives().len() != 1 {
            return Err("expected one Oxide player primitive".into());
        }
        let primitive = mesh
            .primitives()
            .next()
            .ok_or("missing Oxide player primitive")?;
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            return Err("expected triangle geometry".into());
        }
        let reader = primitive.reader(buffer);
        let positions = reader.read_positions().ok_or("missing positions")?;
        let n = positions.len();
        let normals = reader.read_normals().ok_or("missing normals")?;
        let uv = reader
            .read_tex_coords(0)
            .ok_or("missing albedo texture coordinates")?
            .into_f32();
        let indices: Vec<_> = reader
            .read_indices()
            .ok_or("missing indices")?
            .into_u32()
            .collect();
        let joint = reader.read_joints(0).ok_or("missing joints")?.into_u16();
        let weights = reader.read_weights(0).ok_or("missing weights")?.into_f32();
        if !(1..=100_000).contains(&n)
            || indices.len() > 600_000
            || indices.len() % 3 != 0
            || indices.iter().any(|&index| index as usize >= n)
        {
            return Err("invalid or oversized Oxide geometry".into());
        }
        let pbr = primitive.material().pbr_metallic_roughness();
        let [r, g, b, _] = pbr.base_color_factor();
        let albedo = pbr
            .base_color_texture()
            .ok_or("missing Oxide player albedo")?
            .texture()
            .source();
        let gltf::image::Source::View { view, .. } = albedo.source() else {
            return Err("the Oxide player albedo must be embedded".into());
        };
        let end = view
            .offset()
            .checked_add(view.length())
            .ok_or("invalid Oxide albedo length")?;
        let texels = blob
            .get(view.offset()..end)
            .ok_or("truncated Oxide albedo")?;
        let mut image = image::ImageReader::new(Cursor::new(texels))
            .with_guessed_format()
            .map_err(|error| error.to_string())?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        image.limits(limits);
        let image = image
            .decode()
            .map_err(|error| error.to_string())?
            .into_rgb8();
        if image.width() == 0 || image.height() == 0 {
            return Err("empty Oxide player albedo".into());
        }
        let mut points = Vec::with_capacity(n);
        for ((((position, normal), uv), joints), weights) in
            positions.zip(normals).zip(uv).zip(joint).zip(weights)
        {
            let position = Vec3::from(position);
            let normal = Vec3::from(normal);
            let sum = weights.iter().sum::<f32>();
            if !position.is_finite()
                || !normal.is_finite()
                || !Vec2::from(uv).is_finite()
                || weights.iter().any(|w| *w < 0.0)
                || !sum.is_finite()
                || sum <= 0.0
                || joints.iter().any(|&j| j as usize >= bones.len())
            {
                return Err("invalid Oxide player vertex weights".into());
            }
            let [red, green, blue] = sample(&image, uv);
            points.push(SkinPoint {
                vertex: Vertex::new(position, normal, [r * red, g * green, b * blue], SURFACE),
                joints,
                weights: weights.map(|w| w / sum),
            });
        }
        if points.len() != n {
            return Err("mismatched Oxide player vertex buffers".into());
        }
        Ok(Self {
            bones,
            motion_rig,
            pelvis,
            spine,
            legs,
            arms,
            points,
            indices,
        })
    }

    pub(super) fn motion_rig(&self) -> Option<&MotionRig> {
        self.motion_rig.as_ref()
    }

    pub(super) fn mesh(
        &self,
        pose: Option<SnowPose>,
        effort: f32,
        animation: Option<&MotionRotations>,
    ) -> Mesh {
        let Some(pose) = pose else {
            return Mesh::default();
        };
        let palette = self.palette(pose, effort, animation);
        let vertices = self
            .points
            .iter()
            .map(|point| {
                let p = Vec3::from(point.vertex.position);
                let n = Vec3::from(point.vertex.normal);
                let (position, normal) = point
                    .joints
                    .iter()
                    .zip(point.weights)
                    .filter(|(_, w)| *w > 0.0)
                    .fold(
                        (Vec3::ZERO, Vec3::ZERO),
                        |(position, normal), (&joint, weight)| {
                            let bone = palette[joint as usize];
                            (
                                position + bone.point(p) * weight,
                                normal + bone.rotation * n * weight,
                            )
                        },
                    );
                Vertex::new(
                    position,
                    normal.normalize_or(Vec3::Y),
                    point.vertex.color,
                    SURFACE,
                )
            })
            .collect();
        Mesh {
            vertices,
            indices: self.indices.clone(),
        }
    }

    fn palette(
        &self,
        pose: SnowPose,
        effort: f32,
        animation: Option<&MotionRotations>,
    ) -> Vec<Transform> {
        let effort = effort.clamp(0.0, 1.0);
        let yaw = pose.direction.x.atan2(pose.direction.y);
        let rotation = Quat::from_rotation_y(yaw);
        let forward = rotation * Vec3::Z;
        let lateral = rotation * Vec3::X;

        let rest = |joint: usize| self.bones[joint].rest;
        let mut pelvis = pose.pelvis;
        // Recenter the render rig on planted ankles before solving IK. The
        // controller and the recorded sole positions remain unchanged.
        for _ in 0..4 {
            for (leg, ankle) in self.legs.into_iter().zip(pose.ankles) {
                let thigh = rest(leg.lower) - rest(leg.upper);
                let shin = rest(leg.end) - rest(leg.lower);
                let radius = (thigh.length() + shin.length()) * 0.995;
                let hip = pelvis + rotation * (rest(leg.upper) - rest(self.pelvis));
                pelvis += ankle + (hip - ankle).clamp_length_max(radius) - hip;
            }
        }

        // Keep the pelvis on the walking controller's facing. Letting the clip
        // twist the hip root moves the leg origins enough to break the
        // sub-2 mm planted-ankle contract in deep snow. The authored spine and
        // arms still carry the body motion.
        let hips = Transform::pivot(rest(self.pelvis), pelvis, rotation);
        let mut targets = vec![None; self.bones.len()];
        targets[self.pelvis] = Some(hips);
        let is_leg_chain = |index: usize| {
            let mut current = Some(index);
            while let Some(joint) = current {
                if self
                    .legs
                    .iter()
                    .any(|leg| leg.upper == joint || leg.lower == joint || leg.end == joint)
                {
                    return true;
                }
                current = self.bones[joint].parent;
            }
            false
        };
        if let Some(clips) = animation {
            // The authored rotation palette is a world-space delta. Apply it
            // after the facing yaw so the actor still turns in world space.
            for (index, bone) in self.bones.iter().enumerate() {
                if index == self.pelvis || is_leg_chain(index) {
                    continue;
                }
                let Some(parent) = bone.parent else {
                    continue;
                };
                let Some(parent_transform) = targets[parent] else {
                    continue;
                };
                let current = parent_transform.point(rest(index));
                targets[index] = Some(Transform::pivot(
                    rest(index),
                    current,
                    (rotation * clips[index]).normalize(),
                ));
            }
        } else {
            let lean = Quat::from_axis_angle(lateral, 0.1 + 0.36 * effort);
            targets[self.spine] = Some(Transform::pivot(
                rest(self.spine),
                hips.point(rest(self.spine)),
                lean * rotation,
            ));
            let chest = targets[self.spine].unwrap_or(hips);
            let stride = (pose.ankles[1] - pose.ankles[0])
                .dot(forward)
                .clamp(-0.6, 0.6);
            for (arm, sign) in self.arms.into_iter().zip([-1.0, 1.0]) {
                let shoulder = chest.point(rest(arm.upper));
                let length = (rest(arm.lower) - rest(arm.upper)).length()
                    + (rest(arm.end) - rest(arm.lower)).length();
                let direction = Vec3::NEG_Y * (0.87 - effort * 0.5)
                    + forward * (0.19 + stride * sign * 0.42 + effort * 0.9)
                    + lateral * (0.14 - 0.36 * effort) * sign;
                self.solve(
                    &mut targets,
                    arm,
                    shoulder,
                    shoulder + direction.normalize_or(Vec3::NEG_Y) * length * 0.89,
                    (forward + lateral * sign * 0.35).normalize(),
                    rotation,
                    rotation,
                );
            }
        }

        for (index, leg) in self.legs.into_iter().enumerate() {
            let foot_right = pose.foot_up[index]
                .cross(pose.foot_forward[index])
                .normalize_or(lateral);
            let foot_rotation = Quat::from_mat3(&bevy_math::Mat3::from_cols(
                foot_right,
                pose.foot_up[index],
                pose.foot_forward[index],
            ));
            self.solve(
                &mut targets,
                leg,
                hips.point(rest(leg.upper)),
                pose.ankles[index],
                forward,
                foot_rotation,
                rotation,
            );
        }

        if let Some(clips) = animation {
            for index in 0..self.bones.len() {
                if targets[index].is_some() {
                    continue;
                }
                let Some(parent) = self.bones[index].parent else {
                    continue;
                };
                let Some(parent_transform) = targets[parent] else {
                    continue;
                };
                targets[index] = Some(Transform::pivot(
                    rest(index),
                    parent_transform.point(rest(index)),
                    (rotation * clips[index]).normalize(),
                ));
            }
        }

        let mut inherited: Vec<Transform> = Vec::with_capacity(self.bones.len());
        for (index, bone) in self.bones.iter().enumerate() {
            inherited.push(
                targets[index]
                    .unwrap_or_else(|| bone.parent.map_or(hips, |parent| inherited[parent])),
            );
        }
        inherited
    }

    fn solve(
        &self,
        targets: &mut [Option<Transform>],
        limb: Limb,
        start: Vec3,
        goal: Vec3,
        pole: Vec3,
        end_rotation: Quat,
        facing: Quat,
    ) {
        let rest = |joint: usize| self.bones[joint].rest;
        let upper = rest(limb.lower) - rest(limb.upper);
        let lower = rest(limb.end) - rest(limb.lower);
        let (a, b) = (upper.length(), lower.length());
        let axis = (goal - start).normalize_or(Vec3::NEG_Y);
        let distance = start
            .distance(goal)
            .clamp((a - b).abs() + 1e-4, a + b - 1e-4);
        let along = (a * a - b * b + distance * distance) / (2.0 * distance);
        let knee = start
            + axis * along
            + (pole - axis * pole.dot(axis)).normalize_or(axis.any_orthonormal_vector())
                * (a * a - along * along).max(0.0).sqrt();
        let end = start + axis * distance;
        let aim = |offset: Vec3, direction: Vec3| {
            Quat::from_rotation_arc(facing * offset.normalize(), direction.normalize()) * facing
        };
        targets[limb.upper] = Some(Transform::pivot(
            rest(limb.upper),
            start,
            aim(upper, knee - start),
        ));
        targets[limb.lower] = Some(Transform::pivot(
            rest(limb.lower),
            knee,
            aim(lower, end - knee),
        ));
        targets[limb.end] = Some(Transform::pivot(rest(limb.end), end, end_rotation));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the existing Oxide Andreas Xirtus local GLB mount"]
    fn mounted_andreas_keeps_pose_ankles_and_source_geometry() {
        let player = Andreas::load()
            .expect("valid Oxide mount")
            .expect("mounted asset");
        let facing = Vec2::new(0.6, 0.8);
        let forward = Vec3::new(facing.x, 0.0, facing.y);
        // Deliberately ask for more extension than the source leg length.
        // The skin must shift its pelvis instead of moving the planted foot.
        let pose = SnowPose {
            pelvis: Vec3::new(16.0, 4.8, 12.0),
            direction: facing,
            ankles: [Vec3::new(15.91, 3.88, 11.95), Vec3::new(16.21, 4.19, 12.16)],
            foot_forward: [forward; 2],
            foot_up: [Vec3::Y; 2],
        };
        let palette = player.palette(pose, 0.6, None);
        let mut error = 0.0_f32;
        for (leg, target) in player.legs.into_iter().zip(pose.ankles) {
            let ankle = palette[leg.end].point(player.bones[leg.end].rest);
            error = error.max(ankle.distance(target));
        }
        let mesh = player.mesh(Some(pose), 0.6, None);
        assert!(error < 0.002, "anchored ankle drift: {error}m");
        assert_eq!(mesh.vertices.len(), player.points.len());
        assert_eq!(mesh.indices, player.indices);
        assert!(mesh.vertices.len() > 40_000 && mesh.indices.len() > 75_000);
        assert!(mesh.vertices.iter().all(|v| {
            Vec3::from(v.position).is_finite()
                && Vec3::from(v.normal).is_normalized()
                && Vec3::from(v.position).distance(pose.pelvis) < 2.0
        }));
        let color = mesh
            .vertices
            .iter()
            .step_by(127)
            .map(|v| v.color.map(f32::to_bits))
            .collect::<std::collections::BTreeSet<_>>();
        assert!(
            color.len() > 200,
            "the source albedo must reach the posed mesh"
        );
        println!(
            "Andreas Xirtus: {} bones, {} vertices, {} triangles, {:.2}mm max ankle drift",
            player.bones.len(),
            mesh.vertices.len(),
            mesh.indices.len() / 3,
            error * 1000.0
        );

        let rig = player.motion_rig().expect("24-joint motion skeleton");
        let motion_directory = find_oxide_motion_directory().expect("Oxide motion archive");
        let mut motion =
            CharacterHyperMotion::load(&motion_directory).expect("authored Hyper locomotion");
        let animation = motion
            .sample(rig, 1.8, 0.25, 0.0)
            .expect("animated Andreas rotations");
        assert!(animation.iter().any(|rotation| rotation.w.abs() < 0.999));
        let palette = player.palette(pose, 0.6, Some(&animation));
        let mut animated_error = 0.0_f32;
        for (leg, target) in player.legs.into_iter().zip(pose.ankles) {
            let ankle = palette[leg.end].point(player.bones[leg.end].rest);
            animated_error = animated_error.max(ankle.distance(target));
        }
        assert!(
            animated_error < 0.002,
            "animated anchored ankle drift: {animated_error}m"
        );
        let animated = player.mesh(Some(pose), 0.6, Some(&animation));
        assert!(animated.vertices.iter().all(|v| {
            Vec3::from(v.position).is_finite() && Vec3::from(v.normal).is_normalized()
        }));
        eprintln!(
            "Oxide Hyper walk sample: maximum joint rotation {:.3} rad, animated ankle drift {:.2}mm",
            animation
                .iter()
                .map(|rotation| 2.0 * rotation.w.abs().clamp(-1.0, 1.0).acos())
                .fold(0.0_f32, f32::max),
            animated_error * 1000.0
        );
    }
}

fn sample(image: &image::RgbImage, uv: [f32; 2]) -> [f32; 3] {
    let x = uv[0].clamp(0.0, 1.0) * (image.width() - 1) as f32;
    let y = uv[1].clamp(0.0, 1.0) * (image.height() - 1) as f32;
    let [a, b, c, d] = [
        (x.floor(), y.floor()),
        (x.ceil(), y.floor()),
        (x.floor(), y.ceil()),
        (x.ceil(), y.ceil()),
    ]
    .map(|(x, y)| {
        let pixel = image.get_pixel(x as u32, y as u32);
        Vec3::from(pixel.0.map(|component| {
            let v = f32::from(component) / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        }))
    });
    a.lerp(b, x.fract())
        .lerp(c.lerp(d, x.fract()), y.fract())
        .to_array()
}
