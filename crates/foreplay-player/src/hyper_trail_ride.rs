// SPDX-License-Identifier: MPL-2.0
//! Wayfarer trail extension. Reuse the local animal skin with an independent
//! palette. The gait, altered proportions, antlers and tack are original.
use super::*;
use foreplay_core::motion_warping::solve_two_bone_leg_ik;
use foreplay_player::hyper::session::Steed;
use std::f32::consts::{FRAC_PI_2, TAU};

#[path = "hyper_trail_tack.rs"]
mod tack;
const SCALE: Vec3 = Vec3::new(1.33, 1.34, 1.53);
const N: usize = 45;
fn frame(s: Steed) -> Mat4 {
    let bounce = 0.043 * strength(s) * (TAU * 2. * s.phase).sin();
    Mat4::from_rotation_translation(
        Quat::from_rotation_y(FRAC_PI_2 - s.yaw),
        s.feet + Vec3::Y * bounce,
    )
}
fn strength(s: Steed) -> f32 {
    (s.speed / 4.).min(1.)
}
fn move_joint(p: Vec3, to: Vec3, q: Quat) -> Mat4 {
    Mat4::from_rotation_translation(q, to - q * p)
}
fn swing(u: Vec3, v: Vec3) -> Quat {
    Quat::from_rotation_arc(u.normalize(), v.normalize())
}

/// Reach both stirrups and the front horn with independent limb chains.
/// Rotate all twist/corrective descendants with their owning limb.
pub(super) fn rider(
    s: Steed,
    names: &[String],
    parents: &[i32],
    world: &mut [Mat4],
) -> Result<(), String> {
    let find = |key: &str| {
        names
            .iter()
            .position(|n| n.eq_ignore_ascii_case(key))
            .ok_or("Missing trail rig joint")
    };
    let pose = frame(s);
    let weight = s.seated();
    let pelvis = world[find("pelvis")?].w_axis.truncate();
    let aim = pose.transform_point3(Vec3::new(0., 1.72, 0.));
    let hinge = Quat::from_axis_angle(
        pose.z_axis.truncate(),
        -weight * (0.075 + 0.13 * strength(s)),
    );
    let center = pelvis.lerp(aim, weight);
    let offset = move_joint(pelvis, center, hinge);
    for m in world.iter_mut() {
        *m = offset * *m;
    }
    for (chain, sign, leg) in [
        (["thigh_l", "calf_l", "foot_l"], -1., true),
        (["thigh_r", "calf_r", "foot_r"], 1., true),
        (["upperarm_l", "lowerarm_l", "hand_l"], -1., false),
        (["upperarm_r", "lowerarm_r", "hand_r"], 1., false),
    ] {
        let [a, b, c] = chain.map(find);
        let ids = [a?, b?, c?];
        let [a, b, c] = ids.map(|i| world[i].w_axis.truncate());
        let (target, pole) = if leg {
            (
                Vec3::new(0.11, 1.065, sign * 0.41),
                Vec3::new(1., 0., sign * 0.66),
            )
        } else {
            (
                Vec3::new(0.39, 1.82, sign * 0.125),
                Vec3::new(-0.2, -1., sign * 0.62),
            )
        };
        let dest = c.lerp(pose.transform_point3(target), weight);
        let pole = (b - a).lerp(pose.transform_vector3(pole), weight);
        let sol = solve_two_bone_leg_ik(a, dest, pole, b.distance(a), c.distance(b));
        let mid = sol.knee_pos;
        let end = sol.foot_pos;
        let corrections = [
            move_joint(a, a, swing(b - a, mid - a)),
            move_joint(b, mid, swing(c - b, end - mid)),
            Mat4::from_translation(end - c),
        ];
        for (i, m) in world.iter_mut().enumerate() {
            let mut j = i as i32;
            while j >= 0 {
                if let Some(index) = ids.iter().position(|k| *k == j as usize) {
                    *m = corrections[index] * *m;
                    break;
                }
                j = parents[j as usize];
            }
        }
    }
    Ok(())
}

fn gait(s: Steed, bind: &[Mat4; N], ground: [f32; 4]) -> [Mat4; N] {
    let world = frame(s) * Mat4::from_scale(SCALE);
    let bounce = (world.w_axis.y - s.feet.y) / SCALE.y;
    let neck_rot = Quat::from_rotation_z(0.065 * strength(s) * (TAU * s.phase).cos());
    let tail_rot = Quat::from_rotation_y(0.44 * strength(s) * (TAU * s.phase).sin());
    pose_deer_limbs(
        bind,
        world,
        bounce,
        strength(s),
        s.phase,
        ground.map(|g| g / SCALE.y),
        neck_rot,
        tail_rot,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pose_deer_limbs(
    bind: &[Mat4; N],
    world: Mat4,
    bounce: f32,
    walk_strength: f32,
    step_phase: f32,
    ground_local: [f32; 4],
    neck_rot: Quat,
    tail_rot: Quat,
) -> [Mat4; N] {
    let mut skin = [Mat4::IDENTITY; N];
    let point = |i: usize| bind[i].w_axis.truncate();
    // Diagonal pairs alternate while each hoof follows a support stroke then a lifted return.
    for (i, (a, b, c, end, toe, twist)) in [
        (16, 17, 18, 19, 20, 22),
        (23, 24, 25, 26, 27, 29),
        (33, 34, 35, 36, 37, 38),
        (39, 40, 41, 42, 43, 44),
    ]
    .into_iter()
    .enumerate()
    {
        let phase = (step_phase + if i == 0 || i == 3 { 0. } else { 0.5 }).fract();
        let (stride, lift) = if phase < 0.31 {
            (0.5 - phase / 0.31, 0.)
        } else {
            let u = (phase - 0.31) / 0.69;
            (
                -0.5 + u * u * (3. - 2. * u),
                (u * std::f32::consts::PI).sin().powi(2),
            )
        };
        let swing_x = walk_strength * stride * (3.6 * 0.31 / SCALE.x);
        let height = ground_local[i] - bounce + walk_strength * lift * 0.21;
        let hip = point(a);
        let knee = point(b);
        let ankle = point(c);
        let hoof = point(end);
        let dest = hoof + Vec3::new(swing_x, height, 0.);
        let hock_dir = (ankle - hoof - Vec3::X * (0.41 * swing_x)).normalize();
        let hock = dest + hock_dir * ankle.distance(hoof);
        let pole = if i < 2 { Vec3::NEG_X } else { Vec3::X };
        // The proximal joint can glide with the shoulder or hip. Keep
        // the three distal segment lengths and planted hoof position.
        let upper = hip.distance(knee);
        let lower = knee.distance(ankle);
        let root = hock + (hip - hock).clamp_length_max(upper + lower - 0.002);
        let sol = solve_two_bone_leg_ik(root, hock, pole, upper, lower);
        let mid = sol.knee_pos;
        let pivot = sol.foot_pos;
        skin[a] = move_joint(hip, root, swing(knee - hip, mid - root));
        skin[b] = move_joint(knee, mid, swing(ankle - knee, pivot - mid));
        skin[c] = move_joint(ankle, pivot, swing(hoof - ankle, dest - pivot));
        skin[end] = Mat4::from_translation(skin[c].transform_point3(hoof) - hoof);
        skin[toe] = skin[end];
        skin[twist] = skin[a];
        if i < 2 {
            skin[toe + 1] = skin[b];
        }
    }
    let neck = point(6);
    skin[6..12].fill(move_joint(neck, neck, neck_rot));
    let tail = point(31);
    skin[31] = move_joint(tail, tail, tail_rot);
    skin.map(|m| world * m)
}

/// Own a second set of bindings. Geometry and textures stay shared with
/// the standing doe, including on frames where both animals are visible.
pub(super) struct Hart {
    color: BindGroup,
    shadow: BindGroup,
    palette: Buffer,
    adornment: Buffer,
    count: u32,
    ready: bool,
    input: Option<(Steed, [f32; 4])>,
}
impl Hart {
    pub(super) fn new(device: &Device, animal: &HyperActor<deer::Doe>) -> Self {
        let palette = device.create_buffer(&BufferDescriptor {
            label: Some("Trail gait"),
            size: 64 * MAX as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame = |camera: &Buffer| {
            device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &animal.globals,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: camera.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: palette.as_entire_binding(),
                    },
                ],
            })
        };
        let vertices = tack::mesh();
        let adornment = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Trail harness"),
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::VERTEX,
        });
        Self {
            color: frame(&animal.camera),
            shadow: frame(&animal.shadow_camera),
            palette,
            adornment,
            count: vertices.len() as u32,
            ready: false,
            input: None,
        }
    }
    pub(super) fn sync(&mut self, g: &foreplay_player::hyper::session::Campaign) {
        self.ready = false;
        self.input = g.trail_steed().map(|s| {
            let pose = frame(s) * Mat4::from_scale(SCALE);
            let support = [
                (0.44, -0.134),
                (0.44, 0.134),
                (-0.46, -0.142),
                (-0.46, 0.142),
            ]
            .map(|(x, z)| {
                let p = pose.transform_point3(Vec3::new(x, 0., z));
                (g.floor.floor(p.x, p.z, s.feet.y + 0.32) - s.feet.y).clamp(-0.18, 0.18)
            });
            (s, support)
        });
    }
    pub(super) fn prepare(&mut self, d: &HyperActor<deer::Doe>, q: &Queue, clip: Mat4, eye: Vec3) {
        self.ready = false;
        let Some((s, floor)) = self.input else {
            return;
        };
        if s.feet.distance_squared(eye) > 100. * 100. {
            return;
        }
        let skin = gait(s, &d.rig.bind, floor).map(|m| m.to_cols_array());
        q.write_buffer(
            &d.camera,
            0,
            bytemuck::cast_slice(&view_uniform(clip, eye, d.sun)),
        );
        q.write_buffer(&self.palette, 0, bytemuck::cast_slice(&skin));
        self.ready = true;
    }
    pub(super) fn draw(&self, d: &HyperActor<deer::Doe>, pass: &mut RenderPass<'_>, shadow: bool) {
        if !self.ready {
            return;
        }
        d.draw_parts(
            pass,
            if shadow { &self.shadow } else { &self.color },
            shadow,
            d.parts.len(),
        );
        pass.set_vertex_buffer(0, self.adornment.slice(..));
        if !shadow {
            pass.set_bind_group(1, d.surface.get(0), &[]);
        }
        pass.draw(0..self.count, 1..2);
    }
}

#[cfg(test)]
pub(super) fn verify(mut s: Steed, bind: &[Mat4; N]) {
    let terrain = [0.048, -0.031, 0.012, -0.084];
    s.speed = 8.;
    let point = |i: usize| bind[i].w_axis.truncate();
    for sample in 0..120 {
        s.phase = sample as f32 / 120.;
        let skin = gait(s, bind, terrain);
        assert!(skin.iter().all(|m| m.is_finite()));
        for (i, a) in [16, 23, 33, 39].into_iter().enumerate() {
            for k in a + 1..=a + 3 {
                let anchor = point(k);
                let gap = skin[k]
                    .transform_point3(anchor)
                    .distance(skin[k - 1].transform_point3(anchor));
                assert!(gap < 0.001, "{sample} joint {k} gap {gap}");
            }
            let hoof = skin[a + 3].transform_point3(point(a + 3).with_y(0.));
            let delta = hoof.y - s.feet.y - terrain[i];
            assert!(delta >= -0.001);
            if (s.phase + if i == 0 || i == 3 { 0. } else { 0.5 }).fract() < 0.31 {
                assert!(
                    delta.abs() < 0.001,
                    "{sample} foot {i} support error {delta}"
                );
            }
        }
    }
}
