//! Head-driven guide preview using rest-length projections and shoulder capsules.

use std::f32::consts::TAU;

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_assets::glb::GlbNode;
use foreplay_physics::persona_cloth::PersonaBodyCapsule;
use foreplay_render::persona_hair_gpu::GroomColliderGpu;

pub(super) const TURN_FRAMES: u16 = 36;

pub(in crate::persona_studio::source_intake) struct TurnRig {
    pub head: usize,
    pivot: Vec3,
    capsules: Vec<PersonaBodyCapsule>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persona_studio::source_intake::groom::GuideRow;
    use bevy_math::{Vec2, Vec4};

    #[test]
    fn head_turn_pins_guide_root_and_projects_hair_off_the_shoulder() {
        let shoulder = PersonaBodyCapsule::new(
            Vec3::new(0.035, 1.42, 0.0),
            Vec3::new(0.22, 1.42, 0.0),
            0.064,
        );
        let rig = TurnRig {
            head: 0,
            pivot: Vec3::new(0.0, 1.50, 0.0),
            capsules: vec![shoulder],
        };
        let rest = [
            Vec3::new(0.018, 1.69, 0.005),
            Vec3::new(0.047, 1.55, 0.002),
            Vec3::new(0.091, 1.42, 0.004),
        ];
        let row = |center| GuideRow {
            center,
            half_width: Vec3::X * 0.006,
            normal: Vec3::Z,
            uv: [Vec2::ZERO, Vec2::ONE],
            color: [Vec4::ONE; 2],
        };
        let mut static_pose = rest.map(row);
        assert!(rig.pose(&mut static_pose, None) > 0);
        for point in &static_pose[1..] {
            assert!(point.center.distance(rig.outside(point.center, 0.004)) < 1e-5);
        }
        let mut turned = rest.map(row);
        rig.pose(&mut turned, Some(9));
        assert!(
            turned[0]
                .center
                .distance(rig.head_delta(9).transform_point3(rest[0]))
                < 1e-6
        );
        assert!(turned[2].center.distance(static_pose[2].center) > 0.004);
    }
}

impl TurnRig {
    pub fn from_skeleton(nodes: &[GlbNode], world: &[Mat4]) -> Option<Self> {
        let find = |name: &str| {
            nodes.iter().find(|n| {
                n.name
                    .as_deref()
                    .is_some_and(|n| n.eq_ignore_ascii_case(name))
            })
        };
        let head = find("head")?.index;
        let position = |i: usize| world[i].transform_point3(Vec3::ZERO);
        let pivot = position(head);
        let neck = find("neck_01").map_or(pivot - Vec3::Y * 0.10, |n| position(n.index));
        let mut capsules = vec![PersonaBodyCapsule::new(neck - Vec3::Y * 0.10, neck, 0.072)];
        for side in ["l", "r"] {
            let Some(joint) = find(&format!("upperarm_{side}")) else {
                continue;
            };
            let shoulder = position(joint.index);
            let inward = shoulder.lerp(neck, 0.56) - Vec3::Y * 0.010;
            let outward = shoulder.lerp(inward, -0.21) - Vec3::Y * 0.009;
            let radius = (0.44 * shoulder.distance(neck)).clamp(0.043, 0.071);
            capsules.push(PersonaBodyCapsule::new(inward, outward, radius));
        }
        Some(Self {
            head,
            pivot,
            capsules,
        })
    }

    fn turn(&self, frame: f32) -> Quat {
        let t = TAU * frame / f32::from(TURN_FRAMES);
        Quat::from_rotation_y(0.56 * t.sin() + 0.07 * (2.0 * t).sin())
            * Quat::from_rotation_z(0.06 * t.sin())
    }

    fn transformed(&self, turn: Quat, p: Vec3) -> Vec3 {
        self.pivot + turn * (p - self.pivot)
    }

    pub fn head_delta(&self, frame: u16) -> Mat4 {
        let turn = self.turn(f32::from(frame % TURN_FRAMES));
        Mat4::from_rotation_translation(turn, self.pivot - turn * self.pivot)
    }

    pub fn gpu_colliders(&self) -> Vec<GroomColliderGpu> {
        self.capsules
            .iter()
            .map(|capsule| GroomColliderGpu {
                start_radius: capsule.a.extend(capsule.radius).to_array(),
                end: capsule.b.extend(0.0).to_array(),
            })
            .collect()
    }

    pub fn skin_world(&self, nodes: &[GlbNode], rest: &[Mat4], frame: u16) -> Vec<Mat4> {
        let delta = self.head_delta(frame);
        let mut world = rest.to_vec();
        let mut pending = vec![self.head];
        while let Some(node) = pending.pop() {
            world[node] = delta * world[node];
            pending.extend(nodes[node].children.iter().copied());
        }
        world
    }

    fn outside(&self, point: Vec3, pad: f32) -> Vec3 {
        self.capsules.iter().fold(point, |p, capsule| {
            let axis = capsule.b - capsule.a;
            let t = ((p - capsule.a).dot(axis) / axis.length_squared().max(1e-8)).clamp(0.0, 1.0);
            let center = capsule.a + t * axis;
            let radial = p - center;
            let radius = capsule.radius + pad;
            if radial.length_squared() < radius * radius {
                center + radial.normalize_or(Vec3::Z) * radius
            } else {
                p
            }
        })
    }

    /// Drive a small guide chain from a skinned root and its authored rest shape.
    /// The constraints run only on guides. The generated clump envelope sets the collision margin.
    pub(super) fn pose(&self, rows: &mut [super::GuideRow], frame: Option<u16>) -> usize {
        let points: Vec<_> = rows.iter().map(|p| p.center).collect();
        let lengths: Vec<_> = points.windows(2).map(|p| p[0].distance(p[1])).collect();
        let n = rows.len();
        let moving = frame.is_some();
        let frame = f32::from(frame.unwrap_or(0) % TURN_FRAMES);
        let phase_start = if moving { -9.0 } else { 0.0 };
        let substeps = if moving {
            ((frame - phase_start) * 2.0) as usize
        } else {
            8
        };
        let first = self.turn(phase_start);
        let mut current: Vec<_> = points.iter().map(|&p| self.transformed(first, p)).collect();
        let mut previous = current.clone();
        let pads: Vec<_> = rows
            .iter()
            .map(|row| (row.half_width.length() * 0.67).clamp(0.004, 0.014))
            .collect();
        let mut contacts = vec![false; n];
        for step in 1..=substeps {
            let t = phase_start + (frame - phase_start) * step as f32 / substeps as f32;
            let rotation = self.turn(t);
            current[0] = self.transformed(rotation, points[0]);
            for i in 1..n {
                let u = i as f32 / (n - 1) as f32;
                let target = self.transformed(rotation, points[i]);
                let old = current[i];
                let follow = 0.105 * (1.0 - u) + 0.025;
                current[i] += (old - previous[i]) * 0.83 + (target - old) * follow;
                current[i].y -= 0.00030 * u;
                previous[i] = old;
            }
            for _ in 0..4 {
                for i in 1..n {
                    let delta = current[i] - current[i - 1];
                    let correction = delta - delta.normalize_or(Vec3::NEG_Y) * lengths[i - 1];
                    if i == 1 {
                        current[i] -= correction;
                    } else {
                        current[i - 1] += correction * 0.5;
                        current[i] -= correction * 0.5;
                    }
                }
                for i in 1..n {
                    let p = self.outside(current[i], pads[i]);
                    if current[i].distance_squared(p) > 1.0e-10 {
                        contacts[i] = true;
                        current[i] = p;
                        previous[i] = previous[i].lerp(p, 0.22);
                    }
                }
            }
        }
        let head_turn = self.turn(frame);
        for (i, row) in rows.iter_mut().enumerate() {
            let before = i.saturating_sub(1);
            let after = (i + 1).min(n - 1);
            let rest = head_turn * (points[after] - points[before]).normalize_or(Vec3::NEG_Y);
            let posed = (current[after] - current[before]).normalize_or(rest);
            let section = if i == 0 {
                head_turn
            } else {
                Quat::from_rotation_arc(rest, posed) * head_turn
            };
            row.center = current[i];
            row.half_width = section * row.half_width;
            row.normal = section * row.normal;
        }
        contacts.into_iter().filter(|contact| *contact).count()
    }
}
