// SPDX-License-Identifier: MPL-2.0
//! Integrated 1P/3P on-foot controller and multi-camera driving controller
//! (`FirstPerson`, `ThirdPerson`, `DrivingChase`, `DrivingCockpit`, `DrivingHood`).

#![forbid(unsafe_code)]

use super::city_plan::CityLayout;
use super::types::{CameraFrame, CameraMode, DynamicMeshDraw, MESH_ID_AVATAR, WORLD_HALF_M};
use super::vehicles::{VehicleFleet, compose_trs_matrix, wrap_angle};
use super::world_gen::AegeanTerrain;

const WALK_SPEED_MPS: f32 = 5.2;
const SPRINT_SPEED_MPS: f32 = 11.0;
const JUMP_VELOCITY_MPS: f32 = 6.8;
const GRAVITY_MPS2: f32 = 19.6;
const ACTOR_COLLISION_RADIUS: f32 = 0.45;
const VEHICLE_ENTER_RADIUS: f32 = 6.0;
const MOUSE_SENSITIVITY: f32 = 0.0024;
const PLAYER_AVATAR_MESH_ID: u32 = MESH_ID_AVATAR;

/// Per-frame player input snapshot consumed by [`PlayerController::step`].
#[derive(Debug, Clone, Copy, Default)]
pub struct InputState {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub sprint: bool,
    pub jump: bool,
    pub handbrake: bool,
    pub mouse_dx: f32,
    pub mouse_dy: f32,
    pub toggle_view_pressed: bool,
    pub interact_pressed: bool,
    pub cycle_car_cam_pressed: bool,
}

/// Unified on-foot (1P/3P) and vehicle driving controller.
#[derive(Debug, Clone)]
pub struct PlayerController {
    pub pos: [f32; 3],
    pub vel_y: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
    pub walk_phase: f32,
    pub mode: CameraMode,
    pub driving_vehicle: Option<usize>,

    // Internal camera & locomotion smoothing state.
    on_foot_mode: CameraMode,
    chase_yaw: f32,
    cam_orbit_yaw: f32,
    horiz_speed: f32,
}

impl PlayerController {
    /// Spawn a new on-foot player controller in First-Person mode.
    pub fn new(spawn_pos: [f32; 3], yaw: f32) -> Self {
        Self {
            pos: spawn_pos,
            vel_y: 0.0,
            yaw,
            pitch: 0.0,
            grounded: true,
            walk_phase: 0.0,
            mode: CameraMode::FirstPerson,
            driving_vehicle: None,
            on_foot_mode: CameraMode::FirstPerson,
            chase_yaw: yaw,
            cam_orbit_yaw: 0.0,
            horiz_speed: 0.0,
        }
    }

    /// Advance player locomotion, vehicle entry/exit, camera mode switches, and vehicle fleet physics.
    pub fn step(
        &mut self,
        dt: f32,
        input: &InputState,
        terrain: &AegeanTerrain,
        layout: &CityLayout,
        fleet: &mut VehicleFleet,
    ) {
        let dt = dt.clamp(0.0, 0.05);

        // Mouse look.
        if self.driving_vehicle.is_some() {
            if input.mouse_dx.abs() > 1e-4 {
                self.cam_orbit_yaw =
                    wrap_angle(self.cam_orbit_yaw - input.mouse_dx * MOUSE_SENSITIVITY);
            } else {
                // Gently recenter free-look orbit behind the car while driving.
                self.cam_orbit_yaw *= (-2.4 * dt).exp();
            }
            self.pitch = (self.pitch - input.mouse_dy * MOUSE_SENSITIVITY).clamp(-0.45, 0.75);
        } else {
            self.yaw = wrap_angle(self.yaw - input.mouse_dx * MOUSE_SENSITIVITY);
            self.pitch = (self.pitch - input.mouse_dy * MOUSE_SENSITIVITY).clamp(-1.35, 1.35);
        }

        // View toggle (`V`): toggles 1P <-> 3P on foot, or cycles driving cameras in a car.
        if input.toggle_view_pressed {
            if self.driving_vehicle.is_some() {
                self.mode = cycle_driving_camera(self.mode);
            } else {
                self.mode = match self.mode {
                    CameraMode::FirstPerson => CameraMode::ThirdPerson,
                    _ => CameraMode::FirstPerson,
                };
                self.on_foot_mode = self.mode;
            }
        }

        // Dedicated car camera cycle (`C`).
        if input.cycle_car_cam_pressed && self.driving_vehicle.is_some() {
            self.mode = cycle_driving_camera(self.mode);
        }

        // Vehicle enter / exit (`E` / `F`).
        if input.interact_pressed {
            if let Some(idx) = self.driving_vehicle {
                self.exit_vehicle(idx, terrain, layout, fleet);
            } else if let Some(idx) = fleet.find_nearest_enterable(self.pos, VEHICLE_ENTER_RADIUS) {
                self.enter_vehicle(idx, fleet);
            }
        }

        if let Some(idx) = self.driving_vehicle {
            if idx < fleet.vehicles.len() {
                let throttle = if input.forward { 1.0 } else { 0.0 };
                let brake = if input.backward { 1.0 } else { 0.0 };
                let steer =
                    (if input.right { 1.0 } else { 0.0 }) - (if input.left { 1.0 } else { 0.0 });

                fleet.step_all(
                    dt,
                    Some(idx),
                    throttle,
                    brake,
                    steer,
                    input.handbrake,
                    terrain,
                    layout,
                );

                let car = &fleet.vehicles[idx];
                self.pos = car.pos;
                self.yaw = car.yaw;
                self.vel_y = 0.0;
                self.grounded = true;
                self.horiz_speed = car.speed_mps;

                // Smoothly align chase camera yaw behind the vehicle heading.
                let yaw_err = wrap_angle(car.yaw - self.chase_yaw);
                let follow_rate = 5.0 + (car.speed_mps * 0.14).min(6.0);
                self.chase_yaw = wrap_angle(self.chase_yaw + yaw_err * (follow_rate * dt).min(1.0));
                return;
            } else {
                // Defensive recovery if vehicle index became invalid.
                self.driving_vehicle = None;
                self.mode = self.on_foot_mode;
            }
        }

        // Step traffic & parked vehicles while player is on foot.
        fleet.step_all(dt, None, 0.0, 0.0, 0.0, false, terrain, layout);
        self.step_on_foot(dt, input, terrain, layout);
    }

    /// Compute eye, target, FOV, and clipping planes for all 5 [`CameraMode`] perspectives.
    pub fn camera_frame(
        &self,
        fleet: &VehicleFleet,
        time_sec: f32,
        sun_dir: [f32; 3],
    ) -> CameraFrame {
        if let Some(idx) = self.driving_vehicle {
            if let Some(car) = fleet.vehicles.get(idx) {
                let fwd = car.forward();
                let left = car.left();
                let speed_t = (car.speed_mps / 45.0).clamp(0.0, 1.0);

                return match self.mode {
                    CameraMode::DrivingCockpit => {
                        // Left-hand driver eye position inside cabin.
                        let eye = [
                            car.pos[0] + left[0] * 0.38 - fwd[0] * 0.12,
                            car.pos[1] + 1.14,
                            car.pos[2] + left[2] * 0.38 - fwd[2] * 0.12,
                        ];
                        let look_yaw = car.yaw + self.cam_orbit_yaw;
                        let look_dir =
                            dir_from_yaw_pitch(look_yaw, (car.pitch * 0.6) + self.pitch * 0.35);
                        let target = [
                            eye[0] + look_dir[0] * 25.0,
                            eye[1] + look_dir[1] * 25.0,
                            eye[2] + look_dir[2] * 25.0,
                        ];
                        CameraFrame {
                            eye,
                            target,
                            fov_y_rad: (72.0_f32 + 6.0 * speed_t).to_radians(),
                            near: 0.08,
                            far: 4500.0,
                            time_sec,
                            sun_dir,
                            first_person: true,
                        }
                    }
                    CameraMode::DrivingHood => {
                        let eye = [
                            car.pos[0] + fwd[0] * 0.62,
                            car.pos[1] + 1.24,
                            car.pos[2] + fwd[2] * 0.62,
                        ];
                        let look_dir = dir_from_yaw_pitch(
                            car.yaw + self.cam_orbit_yaw * 0.5,
                            car.pitch * 0.7 - 0.03,
                        );
                        let target = [
                            eye[0] + look_dir[0] * 30.0,
                            eye[1] + look_dir[1] * 30.0,
                            eye[2] + look_dir[2] * 30.0,
                        ];
                        CameraFrame {
                            eye,
                            target,
                            fov_y_rad: (74.0_f32 + 8.0 * speed_t).to_radians(),
                            near: 0.10,
                            far: 4500.0,
                            time_sec,
                            sun_dir,
                            first_person: true,
                        }
                    }
                    _ => {
                        // Speed-adaptive 3P DrivingChase camera.
                        let cam_yaw = self.chase_yaw + self.cam_orbit_yaw;
                        let cam_fwd = [cam_yaw.sin(), 0.0, cam_yaw.cos()];
                        let back_dist = 5.6 + 1.65 * speed_t;
                        let height = (2.18 + 0.38 * speed_t + self.pitch * 1.4).max(0.85);
                        let eye = [
                            car.pos[0] - cam_fwd[0] * back_dist,
                            car.pos[1] + height,
                            car.pos[2] - cam_fwd[2] * back_dist,
                        ];
                        let target = [
                            car.pos[0] + fwd[0] * (3.2 + 2.5 * speed_t),
                            car.pos[1] + 1.15,
                            car.pos[2] + fwd[2] * (3.2 + 2.5 * speed_t),
                        ];
                        CameraFrame {
                            eye,
                            target,
                            fov_y_rad: (64.0_f32 + 12.0 * speed_t).to_radians(),
                            near: 0.15,
                            far: 4500.0,
                            time_sec,
                            sun_dir,
                            first_person: false,
                        }
                    }
                };
            }
        }

        // On-foot camera frames.
        let look_dir = dir_from_yaw_pitch(self.yaw, self.pitch);
        let right = [-self.yaw.cos(), 0.0, self.yaw.sin()];

        match self.mode {
            CameraMode::ThirdPerson => {
                // Over-the-shoulder 3P camera.
                let cam_dist = 3.75;
                let shoulder_r = 0.48;
                let eye_h = (1.92 - self.pitch * 1.65).clamp(0.65, 3.6);
                let horiz_back = cam_dist * self.pitch.cos().clamp(0.45, 1.0);
                let eye = [
                    self.pos[0] - self.yaw.sin() * horiz_back + right[0] * shoulder_r,
                    self.pos[1] + eye_h,
                    self.pos[2] - self.yaw.cos() * horiz_back + right[2] * shoulder_r,
                ];
                let target = [
                    self.pos[0] + right[0] * (shoulder_r * 0.45) + look_dir[0] * 6.0,
                    self.pos[1] + 1.48 + look_dir[1] * 6.0,
                    self.pos[2] + right[2] * (shoulder_r * 0.45) + look_dir[2] * 6.0,
                ];
                CameraFrame {
                    eye,
                    target,
                    fov_y_rad: 62.0_f32.to_radians(),
                    near: 0.15,
                    far: 4500.0,
                    time_sec,
                    sun_dir,
                    first_person: false,
                }
            }
            _ => {
                // 1P On Foot with subtle speed-scaled headbob.
                let bob_amp = if self.grounded {
                    (self.horiz_speed / WALK_SPEED_MPS).clamp(0.0, 1.5)
                } else {
                    0.0
                };
                let bob_y = (self.walk_phase * 2.0).sin() * 0.042 * bob_amp;
                let bob_x = self.walk_phase.sin() * 0.022 * bob_amp;
                let eye = [
                    self.pos[0] + right[0] * bob_x,
                    self.pos[1] + 1.66 + bob_y,
                    self.pos[2] + right[2] * bob_x,
                ];
                let target = [
                    eye[0] + look_dir[0] * 10.0,
                    eye[1] + look_dir[1] * 10.0,
                    eye[2] + look_dir[2] * 10.0,
                ];
                CameraFrame {
                    eye,
                    target,
                    fov_y_rad: 68.0_f32.to_radians(),
                    near: 0.12,
                    far: 4500.0,
                    time_sec,
                    sun_dir,
                    first_person: true,
                }
            }
        }
    }

    /// Emits the procedural 3P traveler avatar (`mesh_id = 3`) when in `CameraMode::ThirdPerson`.
    pub fn avatar_draw(&self) -> Option<DynamicMeshDraw> {
        if self.driving_vehicle.is_some() || self.mode != CameraMode::ThirdPerson {
            return None;
        }
        let stride_amp = if self.grounded {
            (self.horiz_speed / WALK_SPEED_MPS).clamp(0.0, 1.4)
        } else {
            0.0
        };
        let bounce_y = (self.walk_phase * 2.0).sin().abs() * 0.065 * stride_amp;
        let lean_pitch = 0.065 * stride_amp + (self.walk_phase * 2.0).cos() * 0.025 * stride_amp;
        let sway_roll = self.walk_phase.sin() * 0.048 * stride_amp;
        let stride_yaw = self.walk_phase.cos() * 0.055 * stride_amp;

        let pos = [self.pos[0], self.pos[1] + bounce_y, self.pos[2]];
        Some(DynamicMeshDraw {
            mesh_id: PLAYER_AVATAR_MESH_ID,
            model_mat: compose_trs_matrix(pos, self.yaw + stride_yaw, lean_pitch, sway_roll),
            tint: [1.0, 1.0, 1.0, 1.0],
        })
    }

    fn enter_vehicle(&mut self, idx: usize, fleet: &mut VehicleFleet) {
        if let Some(car) = fleet.vehicles.get_mut(idx) {
            car.is_traffic = false;
            self.driving_vehicle = Some(idx);
            self.mode = CameraMode::DrivingChase;
            self.chase_yaw = car.yaw;
            self.cam_orbit_yaw = 0.0;
            self.pitch = 0.08;
            self.pos = car.pos;
            self.yaw = car.yaw;
            self.vel_y = 0.0;
            self.grounded = true;
        }
    }

    fn exit_vehicle(
        &mut self,
        idx: usize,
        terrain: &AegeanTerrain,
        layout: &CityLayout,
        fleet: &VehicleFleet,
    ) {
        if let Some(car) = fleet.vehicles.get(idx) {
            let left = car.left();
            let right = car.right();
            let fwd = car.forward();

            // Prefer left door, fallback to right door, behind car, or car center.
            let candidates = [
                [car.pos[0] + left[0] * 2.25, car.pos[2] + left[2] * 2.25],
                [car.pos[0] + right[0] * 2.25, car.pos[2] + right[2] * 2.25],
                [car.pos[0] - fwd[0] * 2.75, car.pos[2] - fwd[2] * 2.75],
                [car.pos[0], car.pos[2]],
            ];

            let mut exit_xz = [car.pos[0], car.pos[2]];
            for [cx, cz] in candidates {
                if !layout.is_blocked_for_actor(cx, cz, ACTOR_COLLISION_RADIUS)
                    && terrain.water_sdf(cx, cz) > -0.6
                {
                    exit_xz = [cx, cz];
                    break;
                }
            }

            self.pos = [
                exit_xz[0],
                terrain.height_at(exit_xz[0], exit_xz[1]),
                exit_xz[1],
            ];
            self.yaw = car.yaw;
        }

        self.vel_y = 0.0;
        self.grounded = true;
        self.pitch = 0.0;
        self.cam_orbit_yaw = 0.0;
        self.driving_vehicle = None;
        self.mode = self.on_foot_mode;
    }

    fn step_on_foot(
        &mut self,
        dt: f32,
        input: &InputState,
        terrain: &AegeanTerrain,
        layout: &CityLayout,
    ) {
        let fwd = [self.yaw.sin(), 0.0, self.yaw.cos()];
        let right = [-self.yaw.cos(), 0.0, self.yaw.sin()];

        let move_f =
            (if input.forward { 1.0 } else { 0.0 }) - (if input.backward { 1.0 } else { 0.0 });
        let move_r = (if input.right { 1.0 } else { 0.0 }) - (if input.left { 1.0 } else { 0.0 });

        let mut wish_x = fwd[0] * move_f + right[0] * move_r;
        let mut wish_z = fwd[2] * move_f + right[2] * move_r;
        let wish_len = wish_x.hypot(wish_z);
        if wish_len > 1e-4 {
            wish_x /= wish_len;
            wish_z /= wish_len;
        }

        let target_speed = if wish_len > 1e-4 {
            if input.sprint {
                SPRINT_SPEED_MPS
            } else {
                WALK_SPEED_MPS
            }
        } else {
            0.0
        };

        let dx = wish_x * target_speed * dt;
        let dz = wish_z * target_speed * dt;

        let blocked = |x: f32, z: f32| -> bool {
            if layout.is_blocked_for_actor(x, z, ACTOR_COLLISION_RADIUS) {
                return true;
            }
            // Allow beach wading up to shallow depth; prevent walking into deep Aegean water.
            terrain.height_at(x, z) < -0.65 && terrain.water_sdf(x, z) < -1.0
        };

        let prev_x = self.pos[0];
        let prev_z = self.pos[2];

        let nx = (self.pos[0] + dx).clamp(-WORLD_HALF_M + 20.0, WORLD_HALF_M - 20.0);
        let nz = (self.pos[2] + dz).clamp(-WORLD_HALF_M + 20.0, WORLD_HALF_M - 20.0);

        if !blocked(nx, nz) {
            self.pos[0] = nx;
            self.pos[2] = nz;
        } else if !blocked(nx, self.pos[2]) {
            self.pos[0] = nx;
        } else if !blocked(self.pos[0], nz) {
            self.pos[2] = nz;
        }

        let moved_dist = (self.pos[0] - prev_x).hypot(self.pos[2] - prev_z);
        self.horiz_speed = if dt > 1e-5 { moved_dist / dt } else { 0.0 };

        // Jump & vertical gravity.
        if input.jump && self.grounded {
            self.vel_y = JUMP_VELOCITY_MPS;
            self.grounded = false;
        }

        self.vel_y -= GRAVITY_MPS2 * dt;
        self.pos[1] += self.vel_y * dt;

        let ground_y = terrain.height_at(self.pos[0], self.pos[2]);
        if self.pos[1] <= ground_y {
            self.pos[1] = ground_y;
            self.vel_y = 0.0;
            self.grounded = true;
        } else if self.grounded && self.pos[1] - ground_y < 0.35 && self.vel_y <= 0.0 {
            // Stick cleanly to downhill slopes & stepped alleys while walking.
            self.pos[1] = ground_y;
            self.vel_y = 0.0;
        }

        if self.grounded && self.horiz_speed > 0.2 {
            self.walk_phase =
                (self.walk_phase + self.horiz_speed * dt * 1.45) % std::f32::consts::TAU;
        }
    }
}

fn cycle_driving_camera(mode: CameraMode) -> CameraMode {
    match mode {
        CameraMode::DrivingChase => CameraMode::DrivingCockpit,
        CameraMode::DrivingCockpit => CameraMode::DrivingHood,
        _ => CameraMode::DrivingChase,
    }
}

#[inline]
fn dir_from_yaw_pitch(yaw: f32, pitch: f32) -> [f32; 3] {
    let cp = pitch.cos();
    [yaw.sin() * cp, pitch.sin(), yaw.cos() * cp]
}
