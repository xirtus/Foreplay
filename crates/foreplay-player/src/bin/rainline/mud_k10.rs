// SPDX-License-Identifier: MPL-2.0
//! The native K10703 chassis on Rainline's cooked Causeway support.

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_physics::{
    RayHit3D,
    vehicle::{RaycastVehicle, VehicleFeelSpec, VehicleInput},
};
use serde::{Deserialize, Serialize};

use super::{ground, mud_trail, mud_trail::MudWheelSurface, road};

mod drive;
mod suspension;
mod transfer;

pub(super) use drive::tread_grip_scale;
use drive::{Drive, TireForce};
pub use suspension::hub;
use suspension::{CG, CG_HEIGHT, Suspension};
pub use transfer::Range;

pub const STEP_S: f32 = 1.0 / 120.0;

#[derive(Clone, Copy, Default)]
pub(super) struct PowderContact {
    pub depth_m: f32,
    pub density_kg_m3: f32,
    pub support_m: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct K10Contact {
    pub position: Vec3,
    pub normal: Vec3,
    pub velocity: Vec3,
    pub load_n: f32,
    pub water_depth_m: f32,
    pub wetness: f32,
    pub mud: f32,
    pub mu: f32,
    pub sink_m: f32,
    pub slip_mps: f32,
    pub slip_ratio: f32,
    pub slip_work_j: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct K10Pose {
    /// Body and axle groups are authored about the road-level front axle datum.
    pub body: Mat4,
    /// Wheel groups are centered at the corresponding nominal [`hub`].
    pub wheels: [Mat4; 4],
    pub axles: [Mat4; 2],
}

#[derive(Clone, Serialize, Deserialize)]
pub struct K10 {
    chassis: RaycastVehicle,
    suspension: Suspension,
    drive: Drive,
    #[serde(skip)]
    contacts: [Option<K10Contact>; 4],
}

impl K10 {
    pub(super) fn validate_checkpoint(&self) -> Result<(), String> {
        let finite = |v: Vec3| v.is_finite() && v.abs().max_element() < 10_000.0;
        if !finite(self.chassis.position)
            || !self.chassis.rotation.is_finite()
            || !finite(self.chassis.linear_velocity)
            || !finite(self.chassis.angular_velocity)
            || !self.chassis.mass.is_finite()
            || self.chassis.mass <= 0.0
            || self.chassis.wheel_states.iter().any(|wheel| {
                !wheel.compression.is_finite()
                    || !wheel.prev_compression.is_finite()
                    || !wheel.steer_angle_rad.is_finite()
                    || !wheel.spin_angle_rad.is_finite()
                    || !finite(wheel.contact_point)
                    || !finite(wheel.contact_normal)
                    || !wheel.suspension_force.is_finite()
                    || !wheel.lateral_force.is_finite()
                    || !wheel.longitudinal_force.is_finite()
                    || !wheel.slip_angle_rad.is_finite()
            })
        {
            return Err("Rainline K10 save contains invalid vehicle state".into());
        }
        self.suspension.validate_checkpoint()?;
        self.drive.validate_checkpoint()?;
        Ok(())
    }

    pub fn spawn(position_under_cg: Vec3, forward: Vec3) -> Self {
        let h = height(position_under_cg.xz());
        let mut chassis = RaycastVehicle::new(
            Vec3::new(position_under_cg.x, h + CG_HEIGHT, position_under_cg.z),
            VehicleFeelSpec::default(),
        );
        let planar = forward.with_y(0.0).normalize_or(Vec3::NEG_Z);
        chassis.rotation = Quat::from_rotation_y((-planar.x).atan2(-planar.z));
        let suspension = Suspension::configure(&mut chassis);
        // Seat on the actual four points before force integration. The K10's
        // front-heavy nominal axle reaction matches its CG datum.
        let seat = std::array::from_fn::<_, 4, _>(|i| {
            let p = (chassis.position + chassis.rotation * (hub(i) - CG)).xz();
            Vec3::new(p.x, height(p), p.y)
        });
        let right = (seat[1] + seat[3] - seat[0] - seat[2]).normalize_or(chassis.right());
        let front = (seat[0] + seat[1] - seat[2] - seat[3]).normalize_or(planar);
        let up = right.cross(front).normalize_or(Vec3::Y);
        let right = front.cross(up).normalize_or(right);
        chassis.rotation = Quat::from_mat3(&Mat3::from_cols(right, up, -front));
        chassis.position = (seat[0] + seat[1]) * 0.31 + (seat[2] + seat[3]) * 0.19 + up * CG_HEIGHT;
        Self {
            chassis,
            suspension,
            drive: Drive::default(),
            contacts: [None; 4],
        }
    }

    pub fn step(&mut self, input: VehicleInput) {
        self.step_with_tread_cake(input, [0.0; 4]);
    }

    pub(super) fn step_with_tread_cake(&mut self, input: VehicleInput, cake: [f32; 4]) {
        self.step_surface(input, cake, None, 0.0);
    }

    pub(super) fn step_with_powder(
        &mut self,
        input: VehicleInput,
        sample: &dyn Fn(Vec2) -> PowderContact,
        plow_drag_n: f32,
    ) {
        self.step_surface(input, [0.0; 4], Some(sample), plow_drag_n);
    }

    fn step_surface(
        &mut self,
        mut input: VehicleInput,
        cake: [f32; 4],
        powder: Option<&dyn Fn(Vec2) -> PowderContact>,
        plow_drag_n: f32,
    ) {
        input.throttle = finite(input.throttle).clamp(-1.0, 1.0);
        input.brake = finite(input.brake).clamp(0.0, 1.0);
        input.steer = finite(input.steer).clamp(-1.0, 1.0);
        let chassis = &mut self.chassis;
        let hits = chassis.wheel_configs.map(|wheel| {
            let top = chassis.position + chassis.rotation * wheel.mount_local;
            let bottom = top - chassis.up() * (wheel.suspension_rest_length + wheel.wheel_radius);
            cast(top, bottom, powder)
        });
        let loads = self.suspension.reactions(STEP_S, chassis, &hits);
        let forces = self.drive.forces(chassis, hits, loads, input, cake, powder);
        self.contacts = forces.map(|f| f.map(|tire| tire.contact));
        advance_chassis(chassis, forces, hits, input.steer, powder, plow_drag_n);
        self.drive.apply(chassis, input);
        self.suspension.update_mounts(chassis);
    }

    pub(super) fn bumper_edge(&self) -> [Vec3; 2] {
        [-BUMPER_HALF_M, BUMPER_HALF_M].map(|x| {
            self.chassis.position + self.chassis.rotation * Vec3::new(x, BUMPER_Y_M, BUMPER_Z_M)
        })
    }

    pub fn position(&self) -> Vec3 {
        self.chassis.position
    }

    pub fn forward(&self) -> Vec3 {
        self.chassis.forward()
    }

    pub fn speed_mps(&self) -> f32 {
        self.chassis.forward_speed()
    }

    pub fn engine_sound_state(&self) -> (f32, f32) {
        (self.drive.rpm, self.drive.throttle)
    }

    pub fn fit_rear_locker(&mut self) {
        self.drive.fit_rear_locker();
    }

    pub fn rear_locker_state(&self) -> (bool, f32) {
        self.drive.rear_locker_state()
    }

    pub fn range(&self) -> Range {
        self.drive.range
    }

    pub fn set_range(&mut self, range: Range) -> bool {
        self.drive.request_range(&mut self.chassis, range)
    }

    pub fn pose(&self) -> K10Pose {
        self.suspension.pose(&self.chassis)
    }

    pub fn contacts(&self) -> [Option<K10Contact>; 4] {
        self.contacts
    }

    pub fn suspension_travel_m(&self) -> [f32; 4] {
        self.suspension.travel()
    }

    pub(super) fn tread_speed_mps(&self) -> [f32; 4] {
        self.drive.tread_speed_mps()
    }
}

fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

pub(super) fn height(p: Vec2) -> f32 {
    mud_trail::support_height(p)
        .or_else(|| road::support_height(p.x, p.y))
        .unwrap_or_else(|| ground::terrain_height(p.x, p.y))
}

fn terrain(p: Vec2) -> MudWheelSurface {
    mud_trail::wheel_surface(p).unwrap_or_else(|| {
        let h = height(p);
        let dx = Vec2::X * 0.12;
        let dz = Vec2::Y * 0.12;
        let normal = Vec3::new(
            height(p - dx) - height(p + dx),
            0.24,
            height(p - dz) - height(p + dz),
        )
        .normalize_or(Vec3::Y);
        MudWheelSurface {
            height_m: h,
            normal,
            wetness: 0.24,
            water_depth_m: 0.0,
            bog_water_depth_m: 0.0,
            saturated_substrate_m: 0.0,
            rut_m: 0.0,
            compaction: 0.46,
            friction: 0.62,
            bearing_fraction: 0.0,
        }
    })
}

fn cast(
    top: Vec3,
    bottom: Vec3,
    powder: Option<&dyn Fn(Vec2) -> PowderContact>,
) -> Option<RayHit3D> {
    let surface = |p| height(p) + powder.map_or(0.0, |sample| sample(p).support_m);

    if top.y < surface(top.xz()) || bottom.y > surface(bottom.xz()) {
        return None;
    }
    let (mut above, mut below) = (0.0, 1.0);
    for _ in 0..15 {
        let middle = (above + below) * 0.5;
        let p = top.lerp(bottom, middle);
        if p.y > surface(p.xz()) {
            above = middle;
        } else {
            below = middle;
        }
    }
    let fraction = (above + below) * 0.5;
    let sample = top.lerp(bottom, fraction);
    let p = sample.xz();
    let normal = if powder.is_some() {
        let dx = Vec2::X * 0.12;
        let dz = Vec2::Y * 0.12;
        Vec3::new(
            surface(p - dx) - surface(p + dx),
            0.24,
            surface(p - dz) - surface(p + dz),
        )
        .normalize_or(Vec3::Y)
    } else {
        terrain(p).normal
    };
    Some(RayHit3D {
        point: sample.with_y(surface(p)),
        distance: top.distance(bottom) * fraction,
        normal,
        body_id: None,
    })
}

// Specialized CombinedGrip branch of Causeway's native `RaycastVehicle::step_with_tire_grip`.
// Foreplay's shared RaycastVehicle holds the chassis state, Ackermann and tire
// definitions. Rainline supplies the front- and rear-beam K10 reactions and
// finite-inertia contact forces before advancing that state once per step.
pub(super) const BUMPER_HALF_M: f32 = 0.91;
const BUMPER_Y_M: f32 = -0.54;
const BUMPER_Z_M: f32 = -1.98;

fn advance_chassis(
    chassis: &mut RaycastVehicle,
    forces: [Option<TireForce>; 4],
    hits: [Option<RayHit3D>; 4],
    steer: f32,
    powder: Option<&dyn Fn(Vec2) -> PowderContact>,
    plow_drag_n: f32,
) {
    let (left, right) = chassis.compute_ackermann_angles(steer);
    let up = chassis.up();
    let mut force = Vec3::NEG_Y * (9.81 * chassis.mass);
    let mut torque = Vec3::ZERO;
    // Carried powder pulls against the same leading edge as local snow pressure.
    let plow_reaction = -chassis.forward() * plow_drag_n;
    let bumper_arm = chassis.rotation * Vec3::new(0.0, BUMPER_Y_M, BUMPER_Z_M);
    force += plow_reaction;
    torque += bumper_arm.cross(plow_reaction);
    if let Some(sample) = powder {
        // The bumper sweeps the unsupported upper layer while the tires load
        // the compressed base. The two half-widths accumulate work separately.
        for lateral in [-BUMPER_HALF_M * 0.5, BUMPER_HALF_M * 0.5] {
            let arm = chassis.rotation * Vec3::new(lateral, BUMPER_Y_M, BUMPER_Z_M);
            let p = chassis.position + arm;
            let snow = sample(p.xz());
            let buried = (height(p.xz()) + snow.depth_m - p.y).clamp(0.0, 0.72);
            let speed = (chassis.linear_velocity + chassis.angular_velocity.cross(arm))
                .dot(chassis.forward());
            let pressure_pa = 725.0 + snow.density_kg_m3 * (10.0 + speed * speed * 1.45);
            let reaction =
                -chassis.forward() * (pressure_pa * buried * 0.9 * (speed / 0.16).clamp(-1.0, 1.0));
            force += reaction;
            torque += arm.cross(reaction);
        }
    }
    // Distribute the underbody load over the fore and aft body. Water stage
    // and flow are sampled independently of the solid wheel support.
    for z in [-1.86, -0.64, 0.68, 1.78] {
        for x in [-0.62, 0.62] {
            let arm = chassis.rotation * Vec3::new(x, -0.54, z);
            let point = chassis.position + arm;
            if powder.is_some_and(|sample| sample(point.xz()).depth_m > 0.04) {
                continue;
            }
            let Some(water) = mud_trail::water_surface(point.xz()) else {
                continue;
            };
            let immersion = (water.height_m - point.y).clamp(0.0, 0.53);
            if immersion <= 0.0 {
                continue;
            }
            let flow = Vec3::new(water.velocity.x, 0.0, water.velocity.y);
            let relative = chassis.linear_velocity + chassis.angular_velocity.cross(arm) - flow;
            let planar = relative.with_y(0.0);
            let density = if water.bog { 1120.0 } else { 1000.0 };
            let buoyancy = density * 9.81 * immersion * 0.094;
            let form_drag = -planar * (0.5 * density * 0.145 * immersion * planar.length());
            let damping = -330.0 * immersion * relative.y;
            let reaction = Vec3::Y * (buoyancy + damping) + form_drag;
            force += reaction;
            torque += arm.cross(reaction);
        }
    }
    for (i, wheel) in chassis.wheel_states.iter_mut().enumerate() {
        let config = chassis.wheel_configs[i];
        wheel.prev_compression = wheel.compression;
        wheel.steer_angle_rad = [left, right, 0.0, 0.0][i];
        if let (Some(tire), Some(hit)) = (forces[i], hits[i]) {
            wheel.grounded = true;
            wheel.contact_point = hit.point;
            wheel.contact_normal = hit.normal;
            wheel.compression = (config.suspension_rest_length
                - (hit.distance - config.wheel_radius).max(0.0))
            .clamp(0.0, config.suspension_travel);
            wheel.suspension_force = tire.contact.load_n;
            wheel.longitudinal_force = tire.longitudinal_force;
            wheel.lateral_force = tire.lateral_force;
            wheel.slip_angle_rad = tire.slip_angle;
            let reaction = hit.normal * tire.contact.load_n
                + tire.tangent * (tire.longitudinal_force - tire.rolling_loss)
                + tire.across * tire.lateral_force;
            force += reaction;
            torque += (hit.point - chassis.position).cross(reaction);
        } else {
            wheel.grounded = false;
            wheel.compression = 0.0;
            wheel.contact_point = chassis.position + chassis.rotation * config.mount_local
                - up * (config.suspension_rest_length + config.wheel_radius);
            wheel.contact_normal = Vec3::ZERO;
            wheel.suspension_force = 0.0;
            wheel.longitudinal_force = 0.0;
            wheel.lateral_force = 0.0;
            wheel.slip_angle_rad = 0.0;
        }
    }
    let speed = chassis.linear_velocity.length();
    force -= chassis.linear_velocity * (speed * chassis.feel.drag_coefficient);
    chassis.linear_velocity += force * STEP_S / chassis.mass;
    chassis.position += chassis.linear_velocity * STEP_S;
    let local_torque = chassis.rotation.inverse() * torque;
    let angular_accel = chassis.rotation * (local_torque / chassis.inertia_diag);
    chassis.angular_velocity =
        (chassis.angular_velocity + angular_accel * STEP_S) * (1.0 - 1.5 * STEP_S);
    let length = chassis.angular_velocity.length();
    if length > 1e-6 {
        let turn = Quat::from_axis_angle(chassis.angular_velocity / length, length * STEP_S);
        chassis.rotation = (turn * chassis.rotation).normalize();
    }
    resolve_frame_contact(chassis);
    chassis.tick += 1;
}

/// The wheel rays supply suspension forces, but a rut lip can hit the frame
/// between the axles or unload both tires on one side. Resolve that contact
/// against the same solid heightfield sampled by the tires.
fn resolve_frame_contact(chassis: &mut RaycastVehicle) {
    let mut deepest = 0.0;
    let mut contact = None;
    for z in [-1.65, -0.48, 0.60, 1.77] {
        for x in [-0.67, 0.67] {
            let arm = chassis.rotation * Vec3::new(x, -0.58, z);
            let point = chassis.position + arm;
            let depth = height(point.xz()) - point.y;
            if depth > deepest {
                deepest = depth;
                contact = Some((point, arm));
            }
        }
    }
    let Some((point, arm)) = contact else {
        return;
    };
    let normal = terrain(point.xz()).normal;
    chassis.position.y += deepest + 0.001;
    let velocity = chassis.linear_velocity + chassis.angular_velocity.cross(arm);
    let inward = velocity.dot(normal).min(0.0);
    let torque_axis = arm.cross(normal);
    let inverse_rotation = chassis.rotation.inverse();
    let inverse_inertia = |v| chassis.rotation * ((inverse_rotation * v) / chassis.inertia_diag);
    let inverse_mass = chassis.mass.recip() + torque_axis.dot(inverse_inertia(torque_axis));
    let impulse = -inward / inverse_mass;
    chassis.linear_velocity += normal * (impulse / chassis.mass);
    chassis.angular_velocity += inverse_inertia(torque_axis * impulse);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mud_k10_solver_reports_less_grip_on_the_same_firm_contacts_with_packed_tread() {
        let start = mud_trail::position_at(2.25, 0.0).unwrap();
        let heading = mud_trail::position_at(3.0, 0.0).unwrap() - start;
        let mut clean = K10::spawn(start, heading);
        let hold = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        for _ in 0..60 {
            clean.step(hold);
        }
        let mut packed = clean.clone();
        clean.step(hold);
        packed.step_with_tread_cake(hold, [1.0; 4]);
        let mut dry_contacts = 0;
        for (dry, dirty) in clean.contacts().into_iter().zip(packed.contacts()) {
            let (dry, dirty) = (dry.unwrap(), dirty.unwrap());
            assert_eq!(dry.position, dirty.position);
            assert!(dirty.mu < dry.mu);
            if dry.water_depth_m < 0.02 {
                assert!(dirty.mu < dry.mu * 0.90);
                dry_contacts += 1;
            }
        }
        assert!(dry_contacts >= 2);
    }

    #[test]
    fn mud_k10_seats_and_crawls_on_the_owned_support() {
        let start = mud_trail::position_at(2.25, 0.0).unwrap();
        let heading = mud_trail::position_at(3.0, 0.0).unwrap() - start;
        let mut rig = K10::spawn(start, heading);
        assert_eq!(rig.range(), Range::FourLow);
        let pose = rig.pose();
        let [fl, fr, rl, rr] = pose.wheels.map(|m| m.transform_point3(Vec3::ZERO));
        assert!((fl.distance(fr) - 1.742).abs() < 1e-5);
        assert!((rl.distance(rr) - 1.742).abs() < 1e-5);
        assert!((fl.distance(rl) - 2.9845).abs() < 1e-5);
        assert!((pose.axles[0].transform_point3(hub(0)) - fl).length() < 1e-5);
        assert!(rig.set_range(Range::FourHigh));
        assert!(rig.set_range(Range::FourLow));
        let mut next = 9;
        let mut grounded = 0;
        let mut deepest = 0.0_f32;
        let mut total_work = 0.0_f32;
        for _ in 0..1550 {
            let xz = rig.position().xz();
            next = (next..next + 13)
                .min_by(|&left, &right| {
                    let d2 = |i| {
                        mud_trail::position_at(i as f32 * 0.25, 0.0)
                            .map_or(f32::INFINITY, |p| p.xz().distance_squared(xz))
                    };
                    d2(left).total_cmp(&d2(right))
                })
                .unwrap();
            let Some(target) = mud_trail::position_at((next + 11) as f32 * 0.25, 0.0) else {
                break;
            };
            let now = rig.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
            let wanted = (target - rig.position()).with_y(0.0).normalize_or(now);
            let error = now.cross(wanted).y.atan2(now.dot(wanted));
            rig.step(VehicleInput {
                throttle: 0.66,
                brake: 0.0,
                steer: (error * 2.45).clamp(-0.8, 0.8),
                handbrake: false,
            });
            for contact in rig
                .contacts()
                .into_iter()
                .flatten()
                .filter(|c| c.load_n > 200.0)
            {
                grounded += 1;
                let bed = mud_trail::support_height(contact.position.xz())
                    .expect("tire stayed on cooked terrace");
                assert!((bed - contact.position.y).abs() < 0.001);
                assert!((0.17..=1.04).contains(&contact.mu));
                assert!(contact.normal.is_normalized());
                deepest = deepest.max(contact.water_depth_m);
                total_work += contact.slip_work_j;
            }
        }
        assert!(rig.position().is_finite() && rig.forward().is_normalized());
        eprintln!(
            "K10 4L reached {:.2} m, {grounded} loaded contacts, deepest {:.3} m, wheel work {:.2} J",
            next as f32 * 0.25,
            deepest,
            total_work
        );
        assert!(next >= 36 && grounded > 3800 && deepest > 0.035 && total_work > 50.0);
    }
}
