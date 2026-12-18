//! Procedural poses for the hostiles: raider walk / aim / machete / stagger /
//! death topple, drone banking and rotor spin. Produces `DynDraw`s.

use super::enemies::{Enemy, EnemyKind, Life};
use super::meshes::{self, RaiderParts};
use crate::mesh::Mesh;
use crate::play::DynDraw;
use bevy_math::{Mat4, Quat, Vec3};
use std::sync::Arc;

#[derive(Debug)]
pub struct EnemyMeshes {
    drone: Arc<Mesh>,
    rotor: Arc<Mesh>,
    torso: Arc<Mesh>,
    head: Arc<Mesh>,
    upper_arm: Arc<Mesh>,
    forearm: Arc<Mesh>,
    thigh: Arc<Mesh>,
    shin: Arc<Mesh>,
    rifle: Arc<Mesh>,
    blade: Arc<Mesh>,
}

impl Default for EnemyMeshes {
    fn default() -> Self {
        let RaiderParts { torso, head, upper_arm, forearm, thigh, shin } = meshes::raider_parts();
        Self {
            drone: Arc::new(meshes::drone_body()),
            rotor: Arc::new(meshes::rotor()),
            torso: Arc::new(torso),
            head: Arc::new(head),
            upper_arm: Arc::new(upper_arm),
            forearm: Arc::new(forearm),
            thigh: Arc::new(thigh),
            shin: Arc::new(shin),
            rifle: Arc::new(meshes::rifle().0),
            blade: Arc::new(meshes::blade()),
        }
    }
}

fn d(mesh: &Arc<Mesh>, model: Mat4) -> DynDraw {
    DynDraw { mesh: mesh.clone(), model }
}

/// Two-bone limb aimed from `root` to `target` with knee/elbow bending toward `pole`.
fn limb(root: Vec3, target: Vec3, pole: Vec3, l1: f32, l2: f32) -> (Mat4, Mat4) {
    let to = target - root;
    let dist = to.length().clamp(0.05, l1 + l2 - 1e-3);
    let dir = to.normalize_or(-Vec3::Y);
    let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let bend = (pole - dir * pole.dot(dir)).normalize_or(Vec3::Z);
    let a = cos_a.acos();
    let upper_dir = dir * a.cos() + bend * a.sin();
    let mid = root + upper_dir * l1;
    let lower_dir = (root + dir * dist - mid).normalize_or(-Vec3::Y);
    let seg = |from: Vec3, dirv: Vec3| Mat4::from_rotation_translation(Quat::from_rotation_arc(-Vec3::Y, dirv), from);
    (seg(root, upper_dir), seg(mid, lower_dir))
}

impl EnemyMeshes {
    pub fn draws(&self, e: &Enemy, out: &mut Vec<DynDraw>) {
        match e.kind {
            EnemyKind::Drone => self.drone(e, out),
            EnemyKind::Raider => self.raider(e, out),
        }
    }

    fn drone(&self, e: &Enemy, out: &mut Vec<DynDraw>) {
        let q = Quat::from_rotation_y(e.yaw) * Quat::from_rotation_x(e.tilt.x) * Quat::from_rotation_z(-e.tilt.y);
        let body = Mat4::from_rotation_translation(q, e.pos);
        out.push(d(&self.drone, body));
        for k in 0..4 {
            let a = std::f32::consts::FRAC_PI_4 + k as f32 * std::f32::consts::FRAC_PI_2;
            let local = Vec3::new(a.sin(), 0.0, a.cos()) * 0.52 + Vec3::Y * 0.1;
            let spin = e.rotor_phase * if k % 2 == 0 { 1.0 } else { -1.0 };
            out.push(d(&self.rotor, body * Mat4::from_rotation_translation(Quat::from_rotation_y(spin), local)));
        }
    }

    fn raider(&self, e: &Enemy, out: &mut Vec<DynDraw>) {
        let yaw_q = Quat::from_rotation_y(e.yaw);
        // death: topple about the feet away from the killing shot
        let (topple, sink) = match e.life {
            Life::Dying(t) => {
                let k = (t / 0.7).min(1.0);
                (k * k * 1.5, (t / 0.7).min(1.0) * 0.12)
            }
            Life::Alive => (0.0, 0.0),
        };
        let fall_axis = Vec3::Y.cross(e.death_dir).normalize_or(Vec3::X);
        let root = Mat4::from_translation(e.pos - Vec3::Y * sink) * Mat4::from_quat(Quat::from_axis_angle(fall_axis, topple)) * Mat4::from_quat(yaw_q);
        let speed = e.vel.length();
        let walk = (speed / 4.0).min(1.0);
        let ph = e.gait * std::f32::consts::TAU;
        let stagger = (e.stagger * 4.0).min(1.0);
        let bob = (ph * 2.0).cos().abs() * 0.04 * walk;
        let hip = Vec3::new(0.0, 0.95 + bob, 0.0);
        let torso_q = Quat::from_rotation_x(0.08 * walk - 0.35 * stagger) * Quat::from_rotation_y((ph).sin() * 0.12 * walk);
        let torso = root * Mat4::from_rotation_translation(torso_q, hip);
        out.push(d(&self.torso, torso));
        // the windup leans back, the swing whips forward
        let wind = if e.windup > 0 { 1.0 - e.windup as f32 / 54.0 } else { 0.0 };
        out.push(d(&self.head, torso * Mat4::from_translation(Vec3::new(0.0, 0.58, 0.0)) * Mat4::from_rotation_x(-0.1 * stagger)));
        // legs (IK to feet planted on a stride ellipse)
        for s in [-1.0f32, 1.0] {
            let p = ph + if s > 0.0 { 0.0 } else { std::f32::consts::PI };
            let stride = 0.38 * walk;
            let foot = Vec3::new(0.12 * s, 0.08 + (p.sin().max(0.0)) * 0.16 * walk, p.cos() * stride);
            let hip_j = hip + Vec3::new(0.1 * s, -0.05, 0.0);
            let (th, sh) = limb(hip_j, foot, Vec3::Z, 0.43, 0.44);
            out.push(d(&self.thigh, root * th));
            out.push(d(&self.shin, root * sh));
        }
        // arms: hold the rifle at the shoulder; the machete arm swings
        let sh_r = Vec3::new(0.2, 0.47, 0.0);
        let sh_l = Vec3::new(-0.2, 0.47, 0.0);
        let melee_mode = e.windup > 0 || e.swing_anim > 0.0;
        let rifle_grip = Vec3::new(0.12, 0.42, 0.32);
        let rifle_xf = Mat4::from_translation(rifle_grip) * Mat4::from_rotation_x(-0.04);
        if !melee_mode {
            out.push(d(&self.rifle, torso * rifle_xf));
            let (u, f) = limb(sh_r, rifle_grip, Vec3::new(0.6, -1.0, -0.3), 0.3, 0.32);
            out.push(d(&self.upper_arm, torso * u));
            out.push(d(&self.forearm, torso * f));
            let (u, f) = limb(sh_l, rifle_grip + Vec3::new(-0.02, 0.0, 0.36), Vec3::new(-0.6, -1.0, 0.0), 0.3, 0.32);
            out.push(d(&self.upper_arm, torso * u));
            out.push(d(&self.forearm, torso * f));
        } else {
            // machete: raised behind the head during windup, slashes down across
            let raise = wind;
            let swing = e.swing_anim;
            let hand = if swing > 0.0 {
                let k = 1.0 - swing;
                Vec3::new(0.35 - 0.6 * k, 0.75 - 0.6 * k, 0.15 + 0.4 * (k * std::f32::consts::PI).sin())
            } else {
                Vec3::new(0.3, 0.45 + 0.4 * raise, 0.1 - 0.25 * raise)
            };
            let (u, f) = limb(sh_r, hand, Vec3::new(1.0, -0.5, -0.5), 0.3, 0.32);
            out.push(d(&self.upper_arm, torso * u));
            out.push(d(&self.forearm, torso * f));
            let blade_dir = if swing > 0.0 { Vec3::new(-0.6, -0.4, 0.7).normalize() } else { Vec3::new(0.1, 0.6 + raise, -0.4 * raise).normalize() };
            out.push(d(&self.blade, torso * Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, blade_dir), hand)));
            let (u, f) = limb(sh_l, Vec3::new(-0.3, 0.3, 0.25), Vec3::new(-1.0, -0.5, 0.0), 0.3, 0.32);
            out.push(d(&self.upper_arm, torso * u));
            out.push(d(&self.forearm, torso * f));
            // rifle slung on the back
            out.push(d(&self.rifle, torso * Mat4::from_rotation_translation(Quat::from_rotation_z(0.7) * Quat::from_rotation_y(std::f32::consts::PI), Vec3::new(0.0, 0.3, -0.25))));
        }
    }
}
