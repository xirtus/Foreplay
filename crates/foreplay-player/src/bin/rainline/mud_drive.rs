// SPDX-License-Identifier: MPL-2.0
//! The Kotor K10 crawl and its tire deposits in Rainline's east timber terrace.

use super::{
    Mesh, View,
    mud_coat::{CoatStats, MudCoat},
    mud_k10::{K10, K10Pose, Range, STEP_S},
    mud_spray::{MudSpray, SprayStats},
    mud_trail,
    mud_wiper::Wiper,
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_physics::vehicle::VehicleInput;
use serde::Serialize;
use std::{collections::VecDeque, sync::Arc};

const SPAWN_M: f32 = 2.4;
const TREAD_CAKE_MAX_M: f32 = 0.0254;

fn trail_height(xz: Vec2) -> f32 {
    mud_trail::support_height(xz).unwrap_or_else(|| super::ground::terrain_height(xz.x, xz.y))
}

fn shed_at_speed(cake: f32, tread_speed: f32, water_depth_m: f32) -> (f32, f32) {
    let free_tread_speed = (tread_speed.abs() - 1.75).max(0.0);
    let submerged = (water_depth_m / 0.22).clamp(0.0, 1.0);
    // Clay jams against the tread in the bog. On emergence the repeated
    // flex of each lug cracks the clay even at low-range rolling speeds.
    let spin_rate = (0.024 * free_tread_speed.powi(2)
        + 1.08 * free_tread_speed / (1.25 + free_tread_speed))
        * (1.0 - 0.967 * submerged);
    let detached = cake * -(-spin_rate * STEP_S).exp_m1();
    ((cake - detached) * (1.0 - STEP_S * 0.012), detached)
}

pub(super) struct Drive {
    truck: K10,
    camera_eye: Vec3,
    remainder: f32,
    tick: u64,
    travel_m: [f32; 4],
    slip_work_j: [f32; 4],
    deposits: VecDeque<Arc<Mesh>>,
    deposited_triangles: usize,
    deposit_revision: u64,
    spray: MudSpray,
    wakes: [[f32; 4]; 24],
    wake_cursor: usize,
    coat: [f32; 4],
    shed_cake: [f32; 4],
    body_coat: MudCoat,
    wiper: Wiper,
    wiped_mud: u64,
}

impl Drive {
    pub fn spawn() -> Result<Self, String> {
        let mut drive = Self::spawn_in(Range::FourLow)?;
        drive.truck.fit_rear_locker();
        Ok(drive)
    }

    fn spawn_in(range: Range) -> Result<Self, String> {
        let start = mud_trail::position_at(SPAWN_M, 0.0).ok_or("missing mud trail spawn")?;
        let ahead =
            mud_trail::position_at(SPAWN_M + 1.0, 0.0).ok_or("missing mud trail heading")?;
        Self::parked(range, start, ahead)
    }

    fn parked(range: Range, start: Vec3, ahead: Vec3) -> Result<Self, String> {
        let mut truck = K10::spawn(start, ahead - start);
        if !truck.set_range(range) {
            return Err(format!(
                "Kotor K10 could not engage {} on the trail",
                range.label()
            ));
        }
        let park = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        for _ in 0..60 {
            truck.step(park);
        }
        let camera_eye = Self::chase_eye(&truck);
        Ok(Self {
            truck,
            camera_eye,
            remainder: 0.0,
            tick: 0,
            travel_m: [0.0; 4],
            slip_work_j: [0.0; 4],
            deposits: VecDeque::new(),
            deposited_triangles: 0,
            deposit_revision: 0,
            spray: MudSpray::new(0x91a2_c577_617e_b0a4),
            wakes: [[0.0; 4]; 24],
            wake_cursor: 0,
            coat: [0.0; 4],
            shed_cake: [0.0; 4],
            body_coat: MudCoat::default(),
            wiper: Wiper::default(),
            wiped_mud: 0,
        })
    }

    pub fn step(&mut self, dt: f32, input: VehicleInput) {
        self.remainder += dt;
        while self.remainder >= STEP_S {
            self.remainder -= STEP_S;
            self.tick += 1;
            self.truck.step_with_tread_cake(input, self.coat);
            self.deposit_mud();
            self.step_mud_surface();
            self.camera_eye = self.camera_eye.lerp(Self::chase_eye(&self.truck), 0.055);
        }
    }

    pub fn set_range(&mut self, range: Range) -> bool {
        self.truck.set_range(range)
    }

    pub fn speed_mps(&self) -> f32 {
        self.truck.speed_mps()
    }

    pub fn engine_sound_state(&self) -> (f32, f32) {
        self.truck.engine_sound_state()
    }

    pub fn position(&self) -> Vec3 {
        self.truck.position()
    }

    pub fn forward(&self) -> Vec3 {
        self.truck.forward()
    }

    pub fn suspension_travel_m(&self) -> [f32; 4] {
        self.truck.suspension_travel_m()
    }

    pub fn contact_depths_m(&self) -> (f32, f32) {
        self.truck
            .contacts()
            .into_iter()
            .flatten()
            .fold((0.0_f32, 0.0_f32), |(water, sink), sample| {
                (water.max(sample.water_depth_m), sink.max(sample.sink_m))
            })
    }

    pub fn wheel_reaction_summary(&self) -> [Option<[f32; 5]>; 4] {
        self.truck
            .contacts()
            .map(|sample| sample.map(|c| [c.load_n, c.mu, c.slip_mps, c.water_depth_m, c.normal.y]))
    }

    pub fn rear_locker_state(&self) -> (bool, f32) {
        self.truck.rear_locker_state()
    }

    pub fn pose(&self) -> K10Pose {
        self.truck.pose()
    }

    pub fn wetness(&self) -> [f32; 4] {
        let contacts = self.truck.contacts();
        std::array::from_fn(|i| {
            self.coat[i].max(contacts[i].map_or(0.0, |sample| {
                (sample.mud + sample.water_depth_m * 4.2).clamp(0.0, 1.0)
            }))
        })
    }

    pub fn tread_cake_m(&self) -> [f32; 4] {
        self.coat.map(|coverage| coverage * TREAD_CAKE_MAX_M)
    }

    pub fn tread_speed_mps(&self) -> [f32; 4] {
        self.truck.tread_speed_mps()
    }

    pub fn tread_grip_multiplier(&self) -> [Option<f32>; 4] {
        let contacts = self.truck.contacts();
        std::array::from_fn(|i| {
            contacts[i].map(|c| {
                super::mud_k10::tread_grip_scale(
                    self.coat[i],
                    (c.water_depth_m / 0.24).clamp(0.0, 1.0),
                )
            })
        })
    }

    pub fn spray_mesh(&self, view: View) -> Mesh {
        self.spray_frame(view).0
    }

    pub fn spray_frame(&self, view: View) -> (Mesh, super::mud_spray::FragmentCounts) {
        let (mut mesh, fragments) = self.spray.mesh(view);
        mesh.append(self.body_coat.drip_mesh(view, self.truck.pose().body));
        (mesh, fragments)
    }

    pub fn wakes(&self) -> [[f32; 4]; 24] {
        self.wakes
    }

    pub fn spray_stats(&self) -> SprayStats {
        self.spray.stats()
    }

    pub fn bilateral_fan(&self) -> (f32, usize) {
        self.spray.bilateral_fan()
    }

    pub fn body_coating(&self) -> &[u8] {
        self.body_coat.pixels()
    }

    pub fn coating_stats(&self) -> CoatStats {
        self.body_coat.stats()
    }

    pub fn wipe_windshield(&mut self) {
        self.wiper.start();
    }

    pub fn wiper_angle(&self) -> f32 {
        self.wiper.angle
    }

    pub fn windshield_wipe_receipt(&self) -> (u32, u64) {
        (self.wiper.sweeps, self.wiped_mud)
    }

    pub fn mud_film(&self) -> [f32; 4] {
        self.body_coat.film()
    }

    pub fn runoff_hold(&mut self) {
        self.step(
            STEP_S,
            VehicleInput {
                brake: 1.0,
                ..Default::default()
            },
        );
    }

    fn step_mud_surface(&mut self) {
        let contacts = self.truck.contacts();
        let pose = self.truck.pose();
        let body = pose.body;
        self.spray
            .step(STEP_S, contacts, self.truck.forward(), body);
        self.body_coat.advance(STEP_S, body);
        for hit in self.spray.take_hits() {
            self.body_coat.stick(hit);
        }
        if self.tick.is_multiple_of(15) {
            self.body_coat.retain_crawl_slurry(contacts);
            for (side, tire) in contacts[..2].iter().enumerate() {
                if let Some(tire) = tire {
                    let water = ((tire.water_depth_m - 0.14) / 0.43).clamp(0.0, 1.0);
                    let slip = ((tire.slip_mps.abs() - 3.2) / 6.8).clamp(0.0, 1.0);
                    let load = (tire.load_n / 3600.0).clamp(0.0, 1.0);
                    // A rolling tire also lifts the bow wash in deep water,
                    // even when the locker keeps tread slip below the spin threshold.
                    let travel = tire.velocity.xz().length();
                    let bow = 0.26 * ((travel - 0.60) / 2.8).clamp(0.0, 1.0) * water;
                    let splash = 1.0 - (1.0 - slip) * (1.0 - bow);
                    self.body_coat
                        .mist_windshield(side, water * splash * load * tire.mud);
                }
            }
        }
        if let Some(blades) = self.wiper.advance(STEP_S) {
            self.wiped_mud += self.body_coat.wipe_windshield(blades);
        }
        if self.tick.is_multiple_of(5) {
            let landings = mud_trail::airborne_splats(self.spray.drain_ground_splats());
            self.record_deposit(landings);
        }
        for wake in &mut self.wakes {
            wake[2] += STEP_S;
            if wake[2] >= 1.6 {
                wake[3] = 0.0;
            }
        }
        let tread_speed = self.truck.tread_speed_mps();
        for (i, contact) in contacts.into_iter().enumerate() {
            let depth = contact.map_or(0.0, |c| c.water_depth_m);
            let (tread, detached) = shed_at_speed(self.coat[i], tread_speed[i], depth);
            self.coat[i] = tread;
            self.shed_cake[i] += detached;
            if self.shed_cake[i] >= 0.014 && tread_speed[i].abs() > 1.75 {
                let amount = std::mem::take(&mut self.shed_cake[i]);
                let wheel = pose.wheels[i];
                let axle = wheel.x_axis.truncate().normalize_or(Vec3::X);
                let outward = axle * if i % 2 == 0 { -1.0 } else { 1.0 };
                let up = contact.map_or(body.y_axis.truncate(), |c| c.normal);
                let forward = self.truck.forward();
                let radial = (up * 0.54 - forward * tread_speed[i].signum()).normalize_or(up);
                let carried = forward * self.truck.speed_mps();
                let velocity = carried
                    + radial.cross(axle) * tread_speed[i]
                    + outward * tread_speed[i].abs() * 0.27;
                let point = wheel.w_axis.truncate() + radial * 0.43 + outward * 0.17;
                self.spray.throw_tread_clod(point, velocity, amount);
            }
            let Some(contact) = contact else { continue };
            let speed = contact.velocity.xz().length();
            let flow = speed + 0.25 * contact.slip_mps.abs();
            let liquid_feed = 0.34 + 0.66 * (contact.water_depth_m / 0.12).clamp(0.0, 1.0);
            let pickup = contact.mud
                * liquid_feed
                * (1.8 * contact.sink_m * flow
                    + 0.72 * contact.water_depth_m.sqrt() * flow
                    + 0.015 * contact.slip_work_j.sqrt());
            self.coat[i] += (1.0 - self.coat[i]) * pickup.clamp(0.0, 3.4) * STEP_S;
            if self.tick % 12 != (i / 2 * 6) as u64 || contact.water_depth_m < 0.023 || flow < 0.24
            {
                continue;
            }
            let load = (contact.load_n / 5000.0).clamp(0.0, 1.0);
            let amplitude = (0.065 * flow * contact.water_depth_m.sqrt() * load).min(0.112);
            let wave = contact.position.xz() + contact.velocity.xz() * 0.065;
            self.wakes[self.wake_cursor] = [wave.x, wave.y, 0.0, amplitude];
            self.wake_cursor = (self.wake_cursor + 1) % self.wakes.len();
        }
    }

    pub fn contact_shadows(&self) -> [[f32; 4]; 4] {
        self.truck.contacts().map(|contact| {
            contact.map_or([0.0; 4], |sample| {
                sample
                    .position
                    .extend((sample.load_n / 4200.0).clamp(0.0, 1.0) * sample.normal.y.max(0.0))
                    .to_array()
            })
        })
    }

    fn deposit_mud(&mut self) {
        for (index, contact) in self.truck.contacts().into_iter().enumerate() {
            let Some(contact) = contact else { continue };
            let motion = contact.velocity.xz();
            self.travel_m[index] += motion.length() * STEP_S;
            self.slip_work_j[index] += contact.slip_work_j;
            if self.travel_m[index] < 0.26 && self.slip_work_j[index] < 680.0 {
                continue;
            }
            let work = std::mem::take(&mut self.slip_work_j[index]);
            self.travel_m[index] = 0.0;
            if contact.wetness < 0.42 || (contact.water_depth_m < 0.008 && work < 15.0) {
                continue;
            }
            let axis = motion.normalize_or(self.truck.forward().xz().normalize_or(Vec2::Y));
            let side = if index % 2 == 0 { -1.0 } else { 1.0 };
            let seed = self.tick << 3 | index as u64;
            let mesh = mud_trail::contact_splats(contact.position.xz(), axis, side, work, seed);
            self.record_deposit(mesh);
        }
    }

    fn record_deposit(&mut self, mesh: Mesh) {
        if !mesh.indices.is_empty() {
            self.deposited_triangles += mesh.indices.len() / 3;
            self.deposit_revision += 1;
            self.deposits.push_back(Arc::new(mesh));
            if self.deposits.len() > 180 {
                self.deposits.pop_front();
            }
        }
    }

    pub fn deposit_revision(&self) -> u64 {
        self.deposit_revision
    }

    pub fn deposit_mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        for deposit in &self.deposits {
            let base = mesh.vertices.len() as u32;
            mesh.vertices.extend_from_slice(&deposit.vertices);
            mesh.indices
                .extend(deposit.indices.iter().map(|index| index + base));
        }
        mesh
    }

    fn chase_eye(truck: &K10) -> Vec3 {
        let heading = truck.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
        let eye = truck.position() - heading * 6.25 + Vec3::Y * 2.12;
        eye.with_y(eye.y.max(trail_height(eye.xz()) + 1.15))
    }

    pub fn view(&self) -> View {
        View {
            eye: self.camera_eye,
            target: self.truck.position() + self.truck.forward() * 2.7 + Vec3::Y * 0.41,
            fov: 60.0,
        }
    }

    fn review_frame(&self) -> ReviewFrame {
        let forward = self.truck.forward().with_y(0.0).normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y);
        let position = self.truck.position();
        let roadside = position + forward * 4.8 + right * 3.0;
        let surface = trail_height(roadside.xz());
        let view = View {
            eye: roadside.with_y((surface + 1.42).max(position.y + 0.33)),
            target: position + forward * 0.18 - Vec3::Y * 0.22,
            fov: 51.0,
        };
        ReviewFrame {
            pose: self.pose(),
            wetness: self.wetness(),
            tread_cake_m: self.tread_cake_m(),
            contact_shadows: self.contact_shadows(),
            deposits: self.deposit_mesh(),
            spray: self.spray_mesh(view),
            wakes: self.wakes(),
            body_coat: self.body_coating().to_vec(),
            mud_film: self.mud_film(),
            view,
        }
    }
}

pub(super) struct ReviewFrame {
    pub pose: K10Pose,
    pub wetness: [f32; 4],
    pub tread_cake_m: [f32; 4],
    pub contact_shadows: [[f32; 4]; 4],
    pub deposits: Mesh,
    pub spray: Mesh,
    pub wakes: [[f32; 4]; 24],
    pub body_coat: Vec<u8>,
    pub mud_film: [f32; 4],
    pub view: View,
}

#[derive(Default, Serialize)]
pub(super) struct DriveReceipt {
    transfer_range: &'static str,
    rear_differential: &'static str,
    ticks: u32,
    end_station_m: f32,
    completed: bool,
    max_distance_from_drive_line_m: f32,
    wheel_contacts: u32,
    puddle_tire_contacts: u32,
    deep_tire_contacts: u32,
    peak_water_depth_m: f32,
    peak_sink_m: f32,
    peak_slip_ratio: f32,
    peak_slip_speed_mps: f32,
    min_wet_grip: Option<f32>,
    max_firmer_grip: f32,
    max_speed_mps: f32,
    slip_work_j: f64,
    suspension_min_m: [f32; 4],
    suspension_max_m: [f32; 4],
    wheel_peak_load_n: [f32; 4],
    wheel_peak_slip_mps: [f32; 4],
    rear_locker_engaged_ticks: u32,
    rear_locker_peak_transfer_nm: f32,
    fresh_deposit_triangles: usize,
    spray: SprayStats,
    body_coat: CoatStats,
}

pub(super) struct Replay {
    pub drive: Drive,
    pub receipt: DriveReceipt,
    stations: Vec<(f32, Vec3)>,
    index: usize,
    goal_m: f32,
    cruise_mps: f32,
    best_water: f32,
    wettest: Option<ReviewFrame>,
}

impl Replay {
    pub fn new(range: Range) -> Result<Self, String> {
        let mut replay = Self::with_shelf_line(range, 0.60, 23.65)?;
        // Fit the same hardware to both matched takes. The separately
        // authored cinematic routes continue to use the open rear axle.
        replay.drive.truck.fit_rear_locker();
        replay.receipt.rear_differential = "G80-style mechanical locker";
        Ok(replay)
    }

    pub fn with_shelf_line(range: Range, shelf_offset: f32, merge_m: f32) -> Result<Self, String> {
        let drive = Drive::spawn_in(range)?;
        let length = mud_trail::route_length().ok_or("missing mud trail length")?;
        let stations = (0..=((length - SPAWN_M) / 0.25).floor() as u32)
            .map(|index| {
                let station = SPAWN_M + index as f32 * 0.25;
                // Pick up the firm submerged shelf on the exit of the same
                // deep line. Apply this exact route to both transfer ranges.
                let peel = ((station - 17.8) / 3.2).clamp(0.0, 1.0);
                let return_to_center = ((station - merge_m) / 4.8).clamp(0.0, 1.0);
                let blend = |t: f32| t * t * (3.0 - 2.0 * t);
                let offset = shelf_offset * blend(peel) * (1.0 - blend(return_to_center));
                mud_trail::position_at(station, offset)
                    .map(|point| (station, point))
                    .ok_or("missing mud trail station")
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::with_route(range, drive, stations, length - 2.8, 3.7))
    }

    /// Independent cinematic take on the same cooked support, in either direction.
    pub fn staged(
        range: Range,
        start_m: f32,
        end_m: f32,
        offset_m: f32,
        cruise_mps: f32,
    ) -> Result<Self, String> {
        let length = (end_m - start_m).abs();
        let intervals = (length / 0.25).ceil().max(4.0) as u32;
        let stations = (0..=intervals)
            .map(|i| {
                let station = start_m + (end_m - start_m) * (i as f32 / intervals as f32);
                mud_trail::position_at(station, offset_m)
                    .map(|point| (station, point))
                    .ok_or("missing cinematic route station")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let drive = Drive::parked(range, stations[0].1, stations[4].1)?;
        let goal = end_m - (end_m - start_m).signum() * 0.65;
        Ok(Self::with_route(range, drive, stations, goal, cruise_mps))
    }

    fn with_route(
        range: Range,
        drive: Drive,
        stations: Vec<(f32, Vec3)>,
        goal_m: f32,
        cruise_mps: f32,
    ) -> Self {
        let travel = drive.suspension_travel_m();
        let receipt = DriveReceipt {
            transfer_range: range.label(),
            rear_differential: "open",
            suspension_min_m: travel,
            suspension_max_m: travel,
            ..Default::default()
        };
        Self {
            drive,
            receipt,
            stations,
            index: 0,
            goal_m,
            cruise_mps,
            best_water: 0.0,
            wettest: None,
        }
    }

    pub fn step(&mut self) -> Result<(), String> {
        if self.receipt.completed {
            self.drive.step(
                STEP_S,
                VehicleInput {
                    brake: 1.0,
                    ..Default::default()
                },
            );
            return Ok(());
        }
        let end = self.stations.len() - 1;
        let position = self.drive.truck.position();
        // Relocate the guide after backing out of a rut before choosing the
        // next forward target.
        let begin = self.index.saturating_sub(20);
        let (offset, distance_sq) = self.stations[begin..=(self.index + 18).min(end)]
            .iter()
            .enumerate()
            .map(|(offset, entry)| (offset, position.xz().distance_squared(entry.1.xz())))
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .ok_or("mud replay route window is empty")?;
        self.index = begin + offset;
        let station = self.stations[self.index].0;
        let receipt = &mut self.receipt;
        receipt.max_distance_from_drive_line_m = receipt
            .max_distance_from_drive_line_m
            .max(distance_sq.sqrt());
        if distance_sq > 2.6_f32.powi(2) {
            self.drive.runoff_hold();
            return Ok(());
        }
        let target = self.stations[(self.index + 12).min(end)].1;
        let desired = (target - position).with_y(0.0).normalize_or(Vec3::Z);
        let heading = self.drive.truck.forward().with_y(0.0).normalize_or(Vec3::Z);
        let heading_error = heading.cross(desired).y.atan2(heading.dot(desired));
        let speed = self.drive.truck.speed_mps();
        self.drive.step(
            STEP_S,
            VehicleInput {
                throttle: ((self.cruise_mps - speed) * 0.53).clamp(0.0, 0.95),
                brake: ((speed - (self.cruise_mps + 0.35)) * 0.48).clamp(0.0, 1.0),
                steer: (heading_error * 1.92).clamp(-1.0, 1.0),
                ..Default::default()
            },
        );
        if !self.drive.truck.position().is_finite() {
            return Err("Kotor K10 replay left finite support".into());
        }
        receipt.ticks += 1;
        receipt.end_station_m = station;
        receipt.completed = if self.stations[0].0 < self.stations[end].0 {
            station >= self.goal_m
        } else {
            station <= self.goal_m
        };
        receipt.max_speed_mps = receipt.max_speed_mps.max(speed);
        for (i, travel) in self
            .drive
            .truck
            .suspension_travel_m()
            .into_iter()
            .enumerate()
        {
            receipt.suspension_min_m[i] = receipt.suspension_min_m[i].min(travel);
            receipt.suspension_max_m[i] = receipt.suspension_max_m[i].max(travel);
        }
        let contacts = self.drive.truck.contacts();
        let loaded_wheels = contacts.iter().flatten().count();
        let mut water = 0.0;
        let (rear_locked, transfer_nm) = self.drive.rear_locker_state();
        receipt.rear_locker_engaged_ticks += u32::from(rear_locked);
        receipt.rear_locker_peak_transfer_nm =
            receipt.rear_locker_peak_transfer_nm.max(transfer_nm.abs());
        for (i, wheel) in contacts.into_iter().enumerate() {
            let Some(wheel) = wheel else { continue };
            receipt.wheel_contacts += 1;
            receipt.wheel_peak_load_n[i] = receipt.wheel_peak_load_n[i].max(wheel.load_n);
            receipt.wheel_peak_slip_mps[i] =
                receipt.wheel_peak_slip_mps[i].max(wheel.slip_mps.abs());
            receipt.peak_sink_m = receipt.peak_sink_m.max(wheel.sink_m);
            receipt.peak_slip_ratio = receipt.peak_slip_ratio.max(wheel.slip_ratio.abs());
            receipt.peak_slip_speed_mps = receipt.peak_slip_speed_mps.max(wheel.slip_mps.abs());
            receipt.peak_water_depth_m = receipt.peak_water_depth_m.max(wheel.water_depth_m);
            receipt.slip_work_j += f64::from(wheel.slip_work_j);
            water += wheel.water_depth_m;
            if wheel.water_depth_m > 0.35 {
                receipt.deep_tire_contacts += 1;
            }
            if wheel.water_depth_m > 0.015 {
                receipt.puddle_tire_contacts += 1;
                receipt.min_wet_grip = Some(
                    receipt
                        .min_wet_grip
                        .map_or(wheel.mu, |old| old.min(wheel.mu)),
                );
            } else {
                receipt.max_firmer_grip = receipt.max_firmer_grip.max(wheel.mu);
            }
        }
        if loaded_wheels >= 3 && water > self.best_water {
            self.best_water = water;
            self.wettest = Some(self.drive.review_frame());
        }
        receipt.fresh_deposit_triangles = self.drive.deposited_triangles;
        receipt.spray = self.drive.spray_stats();
        receipt.body_coat = self.drive.coating_stats();
        Ok(())
    }

    pub fn film_view(&self) -> View {
        let station = self.stations[self.index].0;
        let heading = (self.stations[(self.index + 3).min(self.stations.len() - 1)].1
            - self.stations[self.index.saturating_sub(3)].1)
            .with_y(0.0)
            .normalize_or(
                self.drive
                    .truck
                    .forward()
                    .with_y(0.0)
                    .normalize_or(Vec3::NEG_Z),
            );
        let right = heading.cross(Vec3::Y);
        let position = self.drive.truck.position();
        let close = ((station - 7.5) * 0.18).clamp(0.0, 1.0);
        let roadside = position + heading * (5.4 - close * 2.20) + right * (4.45 - close * 0.93);
        let ground = trail_height(roadside.xz());
        let water = mud_trail::water_surface(roadside.xz()).map_or(ground, |w| w.height_m);
        let mut eye = roadside.with_y(
            (position.y - 0.14 + (1.0 - close) * 0.73)
                .max(ground + 0.88)
                .max(water + 0.52),
        );
        let target = position + heading * 0.14 - Vec3::Y * (0.12 + 0.14 * close);
        for step in 1..=7 {
            let t = step as f32 * 0.093;
            let sample = eye.lerp(target, t);
            let minimum = trail_height(sample.xz()) + 0.13;
            eye.y += ((minimum - sample.y) / (1.0 - t)).max(0.0);
        }
        View {
            eye,
            target,
            fov: 50.0,
        }
    }

    pub fn completed(&self) -> bool {
        self.receipt.completed
    }

    pub fn station_m(&self) -> f32 {
        self.stations[self.index].0
    }

    pub fn route_error_m(&self) -> f32 {
        self.receipt.max_distance_from_drive_line_m
    }

    pub fn deepest_contact_m(&self) -> f32 {
        self.receipt.peak_water_depth_m
    }

    pub fn splash_score(&self) -> f32 {
        let water = self
            .drive
            .truck
            .contacts()
            .into_iter()
            .flatten()
            .map(|sample| sample.water_depth_m)
            .fold(0.0_f32, f32::max);
        water * self.drive.spray_stats().live as f32
    }

    pub fn thick_mud_voxels(&self) -> u32 {
        self.drive.body_coat.stats().thick_voxels
    }

    pub fn runoff_view(&self) -> View {
        let position = self.drive.truck.position();
        let forward = self
            .drive
            .truck
            .forward()
            .with_y(0.0)
            .normalize_or(Vec3::NEG_Z);
        let right = forward.cross(Vec3::Y);
        let eye = position + forward * 3.04 + right * 3.09;
        let ground = trail_height(eye.xz());
        let stage = mud_trail::water_surface(eye.xz()).map_or(ground, |sample| sample.height_m);
        View {
            eye: eye.with_y((position.y + 0.71).max(stage + 1.05).max(ground + 0.72)),
            target: position + forward * 0.43 - Vec3::Y * 0.12,
            fov: 47.0,
        }
    }
}

pub(super) fn replay() -> Result<(DriveReceipt, ReviewFrame), String> {
    let mut run = Replay::new(Range::FourLow)?;
    for _ in 0..120 * 52 {
        run.step()?;
        if run.receipt.completed {
            break;
        }
    }
    let receipt = run.receipt;
    if !receipt.completed
        || receipt.max_distance_from_drive_line_m > 1.70
        || receipt.deep_tire_contacts == 0
        || receipt.peak_water_depth_m < 0.55
        || receipt.rear_locker_engaged_ticks == 0
        || receipt.fresh_deposit_triangles == 0
        || receipt.spray.born == 0
        || receipt
            .min_wet_grip
            .is_none_or(|wet| wet >= receipt.max_firmer_grip)
    {
        return Err(format!(
            "Kotor K10 replay did not climb out of the deep rut: {}",
            serde_json::to_string(&receipt).map_err(|error| error.to_string())?
        ));
    }
    Ok((
        receipt,
        run.wettest.ok_or("Kotor K10 never reached a puddle")?,
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn mud_spin_sheds_packed_tread_faster_on_the_exit_than_in_the_bog() {
        let settle = |speed, depth| {
            (0..120).fold((1.0, 0.0), |(cake, thrown), _| {
                let (remaining, detached) = super::shed_at_speed(cake, speed, depth);
                (remaining, thrown + detached)
            })
        };
        let (parked, idle_throw) = settle(0.0, 0.0);
        let (dry, dry_throw) = settle(10.0, 0.0);
        let (submerged, submerged_throw) = settle(10.0, 0.50);
        assert!(parked > 0.97 && idle_throw == 0.0);
        assert!(dry < 0.22 && dry_throw > 0.75 && dry + dry_throw <= 1.0);
        assert!(submerged > 0.85 && submerged_throw < 0.13);
    }

    #[test]
    fn mud_kotor_k10_crawls_through_the_neptune_ruts() {
        let (receipt, _) = super::replay().expect("Kotor K10 could not crawl the timber terrace");
        assert_eq!(receipt.transfer_range, "4L");
        assert!(receipt.completed && receipt.end_station_m >= 31.8);
        assert!(receipt.peak_water_depth_m > 0.70 && receipt.rear_locker_peak_transfer_nm > 100.0);
        assert!(receipt.peak_sink_m > 0.005);
        assert!(receipt.wheel_contacts > receipt.puddle_tire_contacts);
        assert!(receipt.spray.body_clod_hits > 0 && receipt.body_coat.thick_voxels > 0);
        assert!(receipt.body_coat.crawl_hood_hits >= 12);
        assert!(receipt.body_coat.crawl_arch_hits >= 20);
        assert!(receipt.body_coat.crawl_door_hits >= 12 && receipt.body_coat.crawl_bed_hits >= 12);
        assert!(
            receipt.body_coat.crawl_roof_hits >= 12 && receipt.body_coat.crawl_tailgate_hits >= 12
        );
        assert!(receipt.body_coat.heavy_drips_released > 0);
        assert!(receipt.spray.tread_clods >= 6, "{:?}", receipt.spray);
        println!("{}", serde_json::to_string_pretty(&receipt).unwrap());
    }

    #[test]
    fn mud_four_high_comparison_reaches_the_same_bog() {
        let mut run =
            super::Replay::new(super::Range::FourHigh).expect("park 4H at the shared start");
        let low = super::Replay::new(super::Range::FourLow).expect("park 4L at the shared start");
        assert_eq!(run.drive.pose().body, low.drive.pose().body);
        assert_eq!(run.stations, low.stations);
        assert_eq!(run.receipt.rear_differential, low.receipt.rear_differential);
        for _ in 0..120 * 27 {
            run.step().expect("4H contact state stays finite");
            if run.completed() {
                break;
            }
        }
        assert_eq!(run.receipt.transfer_range, "4H");
        assert!(run.receipt.completed && run.receipt.end_station_m >= 31.8);
        assert!(run.deepest_contact_m() > 0.70 && run.receipt.rear_locker_engaged_ticks > 0);
        assert!(run.receipt.deep_tire_contacts > 120);
        assert!(run.receipt.spray.sheets > 0 && run.receipt.spray.clods > 0);
        assert!(run.receipt.spray.body_clod_hits > 0 && run.receipt.body_coat.thick_voxels > 0);
        assert!(run.receipt.body_coat.crawl_roof_hits >= 12);
        assert!(run.receipt.body_coat.crawl_tailgate_hits >= 12);
        println!("{}", serde_json::to_string_pretty(&run.receipt).unwrap());
    }
}
