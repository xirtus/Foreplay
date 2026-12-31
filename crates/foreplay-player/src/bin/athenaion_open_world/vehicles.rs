// SPDX-License-Identifier: MPL-2.0
//! Vehicles, real raingame GLB car loading with procedural Mediterranean GT fallback,
//! procedural 3P traveler avatar mesh, GTA-style arcade-sim driving physics, and AI coastal traffic.

#![forbid(unsafe_code)]

use super::city_plan::CityLayout;
use super::types::{
    DynamicMeshDraw, MAT_CAR_GLASS, MAT_CAR_METAL, MAT_CAR_PAINT, MAT_CAR_TIRE,
    MAT_FOLIAGE_CYPRESS, MAT_FOLIAGE_OLIVE, MAT_PLASTER, MAT_SKIN_CLOTH, MAT_WOOD, MESH_ID_CLASSIC,
    MESH_ID_COUPE, MESH_ID_SEDAN, MESH_ID_WHEEL, VehicleKind, VehicleSpawn, WORLD_HALF_M,
    WorldVertex,
};
use super::world_gen::AegeanTerrain;

const SEDAN_GLB_PATH: &str = "/Users/xmacbookm5/Projects/j3games/raingame/public/sedan.glb";
const COUPE_GLB_PATH: &str = "/Users/xmacbookm5/Projects/j3games/raingame/public/coupe.glb";
const CLASSIC_GLB_PATH: &str =
    "/Users/xmacbookm5/Projects/j3games/raingame/public/ost-assets/car.glb";
const AVATAR_GLB_PATH: &str = "/Users/xmacbookm5/Projects/j3games/raingame/public/hero/andreas.glb";
const PEDESTRIAN_GLB_PATH: &str =
    "/Users/xmacbookm5/Projects/suprasurfer/assets/fleet/crew-jett.glb";
const YACHT_GLB_PATH: &str = "/Users/xmacbookm5/Projects/suprasurfer/assets/fleet/yacht.glb";
const BOAT_GLB_PATH: &str = "/Users/xmacbookm5/Projects/j3games/raingame/public/boats.glb";
const TREE_A_GLB_PATH: &str =
    "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/island_tree_01.glb";
const TREE_B_GLB_PATH: &str =
    "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/island_tree_02.glb";
const SHRUB_GLB_PATH: &str =
    "/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/shrub_sorrel_01.glb";

/// Indexed triangle mesh for dynamic rigid-body entities (vehicles & 3P player avatar).
#[derive(Debug, Clone, Default)]
pub struct DynamicMeshData {
    pub vertices: Vec<WorldVertex>,
    pub indices: Vec<u32>,
}

/// Bank of dynamic meshes uploaded to the GPU renderer.
///
/// Mesh indices:
/// - `0`: `VehicleKind::Sedan` (`MESH_ID_SEDAN`)
/// - `1`: `VehicleKind::Coupe` (`MESH_ID_COUPE`)
/// - `2`: `VehicleKind::ClassicCar` (`MESH_ID_CLASSIC`)
/// - `3`: 3P Player Avatar (`MESH_ID_AVATAR`)
/// - `4`: Articulated Vehicle Wheel (`MESH_ID_WHEEL`)
/// - `5`: Mediterranean Pedestrian (`MESH_ID_PEDESTRIAN`)
/// - `6`: Aegean Yacht (`MESH_ID_YACHT`)
/// - `7`: Harbor Boat (`MESH_ID_BOAT`)
/// - `8`: Island Tree A (`MESH_ID_TREE_A`)
/// - `9`: Island Tree B (`MESH_ID_TREE_B`)
/// - `10`: Mediterranean Shrub (`MESH_ID_SHRUB`)
#[derive(Debug, Clone)]
pub struct VehicleMeshBank {
    sedan: DynamicMeshData,
    coupe: DynamicMeshData,
    classic: DynamicMeshData,
    avatar: DynamicMeshData,
    wheel: DynamicMeshData,
    pedestrian: DynamicMeshData,
    yacht: DynamicMeshData,
    boat: DynamicMeshData,
    tree_a: DynamicMeshData,
    tree_b: DynamicMeshData,
    shrub: DynamicMeshData,
    car_is_glb: [bool; 3],
}

impl VehicleMeshBank {
    /// Load raingame & suprasurfer `.glb` assets from disk with automatic normalization and
    /// seamless procedural fallback if any file is absent or malformed.
    pub fn load_default() -> Self {
        let sedan_glb = load_glb_mesh(SEDAN_GLB_PATH, 4.45, false, true, MAT_CAR_PAINT);
        let coupe_glb = load_glb_mesh(COUPE_GLB_PATH, 4.35, false, true, MAT_CAR_PAINT);
        let classic_glb = load_glb_mesh(CLASSIC_GLB_PATH, 4.40, false, true, MAT_CAR_PAINT);
        let car_is_glb = [
            sedan_glb.is_some(),
            coupe_glb.is_some(),
            classic_glb.is_some(),
        ];

        let sedan = sedan_glb.unwrap_or_else(|| build_procedural_car(VehicleKind::Sedan));
        let coupe = coupe_glb.unwrap_or_else(|| build_procedural_car(VehicleKind::Coupe));
        let classic = classic_glb.unwrap_or_else(|| build_procedural_car(VehicleKind::ClassicCar));
        let avatar = load_glb_mesh(AVATAR_GLB_PATH, 1.78, true, false, MAT_SKIN_CLOTH)
            .unwrap_or_else(build_procedural_avatar);
        let wheel = build_procedural_wheel();
        let pedestrian = load_glb_mesh(PEDESTRIAN_GLB_PATH, 1.75, true, false, MAT_SKIN_CLOTH)
            .unwrap_or_else(build_procedural_pedestrian);
        let yacht = load_glb_mesh(YACHT_GLB_PATH, 14.5, false, false, MAT_WOOD)
            .unwrap_or_else(build_procedural_yacht);
        let boat = load_glb_mesh(BOAT_GLB_PATH, 9.5, false, false, MAT_WOOD)
            .unwrap_or_else(build_procedural_boat);
        let tree_a = load_glb_mesh(TREE_A_GLB_PATH, 12.5, true, false, MAT_FOLIAGE_OLIVE)
            .unwrap_or_else(build_procedural_tree_olive);
        let tree_b = load_glb_mesh(TREE_B_GLB_PATH, 11.5, true, false, MAT_FOLIAGE_CYPRESS)
            .unwrap_or_else(build_procedural_tree_cypress);
        let shrub = load_glb_mesh(SHRUB_GLB_PATH, 1.6, true, false, MAT_FOLIAGE_OLIVE)
            .unwrap_or_else(build_procedural_shrub);

        Self {
            sedan,
            coupe,
            classic,
            avatar,
            wheel,
            pedestrian,
            yacht,
            boat,
            tree_a,
            tree_b,
            shrub,
            car_is_glb,
        }
    }

    /// Returns `true` if the given car archetype was loaded from a `.glb` (with modeled wheels).
    #[allow(dead_code)]
    pub fn is_glb_car(&self, kind: VehicleKind) -> bool {
        match kind {
            VehicleKind::Sedan => self.car_is_glb[0],
            VehicleKind::Coupe => self.car_is_glb[1],
            VehicleKind::ClassicCar => self.car_is_glb[2],
        }
    }

    /// Returns the ordered dynamic mesh table (`[0..=10]` matching `MESH_ID_*` constants).
    pub fn meshes(&self) -> Vec<DynamicMeshData> {
        vec![
            self.sedan.clone(),
            self.coupe.clone(),
            self.classic.clone(),
            self.avatar.clone(),
            self.wheel.clone(),
            self.pedestrian.clone(),
            self.yacht.clone(),
            self.boat.clone(),
            self.tree_a.clone(),
            self.tree_b.clone(),
            self.shrub.clone(),
        ]
    }
}

/// Active vehicle instance in the Athenaion open world.
#[derive(Debug, Clone)]
pub struct Vehicle {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub speed_mps: f32,
    pub steer_angle: f32,
    pub wheel_spin: f32,
    pub kind: VehicleKind,
    pub color: [f32; 3],
    pub is_traffic: bool,
    pub route_phase: f32,
}

impl Vehicle {
    /// Unit horizontal forward direction (`+Z` rotated by `yaw` around `+Y`).
    #[inline]
    pub fn forward(&self) -> [f32; 3] {
        [self.yaw.sin(), 0.0, self.yaw.cos()]
    }

    /// Unit horizontal right direction (`forward × up`).
    #[inline]
    pub fn right(&self) -> [f32; 3] {
        [-self.yaw.cos(), 0.0, self.yaw.sin()]
    }

    /// Unit horizontal left direction (`up × forward`, driver-side door).
    #[inline]
    pub fn left(&self) -> [f32; 3] {
        [self.yaw.cos(), 0.0, -self.yaw.sin()]
    }

    /// Mesh index in [`VehicleMeshBank::meshes`].
    #[inline]
    pub fn mesh_id(&self) -> u32 {
        match self.kind {
            VehicleKind::Sedan => MESH_ID_SEDAN,
            VehicleKind::Coupe => MESH_ID_COUPE,
            VehicleKind::ClassicCar => MESH_ID_CLASSIC,
        }
    }

    /// Column-major 4×4 model matrix (`T(pos) * R_y(yaw) * R_x(-pitch) * R_z(roll)`).
    pub fn model_matrix(&self) -> [[f32; 4]; 4] {
        compose_trs_matrix(self.pos, self.yaw, self.pitch, self.roll)
    }
}

/// Fleet of all drivable, parked, and AI coastal highway vehicles.
#[derive(Debug, Clone)]
pub struct VehicleFleet {
    pub vehicles: Vec<Vehicle>,
}

impl VehicleFleet {
    /// Instantiate a vehicle fleet from world spawn descriptors.
    pub fn from_spawns(spawns: &[VehicleSpawn]) -> Self {
        let vehicles = spawns
            .iter()
            .map(|s| Vehicle {
                pos: s.pos,
                vel: [0.0; 3],
                yaw: s.yaw,
                pitch: 0.0,
                roll: 0.0,
                speed_mps: 0.0,
                steer_angle: 0.0,
                wheel_spin: 0.0,
                kind: s.kind,
                color: s.color,
                is_traffic: s.is_traffic,
                route_phase: s.route_phase,
            })
            .collect();
        Self { vehicles }
    }

    /// Find the closest vehicle within `max_dist` meters of `pos`.
    pub fn find_nearest_enterable(&self, pos: [f32; 3], max_dist: f32) -> Option<usize> {
        let mut best_idx = None;
        let mut best_sq = max_dist * max_dist;
        for (idx, v) in self.vehicles.iter().enumerate() {
            let dx = v.pos[0] - pos[0];
            let dy = v.pos[1] - pos[1];
            let dz = v.pos[2] - pos[2];
            let d_sq = dx * dx + dy * dy * 0.25 + dz * dz;
            if d_sq <= best_sq {
                best_sq = d_sq;
                best_idx = Some(idx);
            }
        }
        best_idx
    }

    /// Advance driven vehicle physics, AI coastal highway traffic, and parked vehicles.
    #[allow(clippy::too_many_arguments)]
    pub fn step_all(
        &mut self,
        dt: f32,
        driven_idx: Option<usize>,
        throttle: f32,
        brake: f32,
        steer: f32,
        handbrake: bool,
        terrain: &AegeanTerrain,
        layout: &CityLayout,
    ) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        let player_car_pos = driven_idx
            .and_then(|idx| self.vehicles.get(idx))
            .map(|v| v.pos);

        // Snapshot positions for lightweight traffic-to-traffic spacing.
        let positions: Vec<[f32; 3]> = self.vehicles.iter().map(|v| v.pos).collect();

        for (idx, vehicle) in self.vehicles.iter_mut().enumerate() {
            if Some(idx) == driven_idx {
                step_driven_vehicle(
                    vehicle, dt, throttle, brake, steer, handbrake, terrain, layout,
                );
            } else if vehicle.is_traffic {
                step_traffic_vehicle(vehicle, idx, dt, player_car_pos, &positions, terrain);
            } else {
                step_parked_vehicle(vehicle, dt, terrain, layout);
            }
        }
    }

    /// Emit GPU draw instances for every vehicle in the fleet (skipping extra wheel meshes
    /// by default since GLB cars already include modeled wheels).
    pub fn collect_draws(&self) -> Vec<DynamicMeshDraw> {
        self.collect_draws_with_wheels(false)
    }

    /// Emit GPU draw instances for every vehicle in the fleet, optionally adding 4 articulated
    /// procedural wheels per vehicle (for procedural fallback cars).
    pub fn collect_draws_with_wheels(&self, emit_wheels: bool) -> Vec<DynamicMeshDraw> {
        const WHEEL_OFFSETS: [(f32, f32, bool); 4] = [
            (-0.82, 1.38, true),   // Front-right
            (0.82, 1.38, true),    // Front-left
            (-0.82, -1.38, false), // Rear-right
            (0.82, -1.38, false),  // Rear-left
        ];

        let cap = if emit_wheels {
            self.vehicles.len() * 5
        } else {
            self.vehicles.len()
        };
        let mut draws = Vec::with_capacity(cap);
        for v in &self.vehicles {
            let car_mat = v.model_matrix();
            draws.push(DynamicMeshDraw {
                mesh_id: v.mesh_id(),
                model_mat: car_mat,
                tint: [v.color[0], v.color[1], v.color[2], 1.0],
            });

            if emit_wheels {
                for &(wx, wz, is_front) in &WHEEL_OFFSETS {
                    let steer = if is_front { -v.steer_angle } else { 0.0 };
                    let local_wheel = compose_wheel_matrix([wx, 0.34, wz], steer, v.wheel_spin);
                    draws.push(DynamicMeshDraw {
                        mesh_id: MESH_ID_WHEEL,
                        model_mat: mat4_mul(&car_mat, &local_wheel),
                        tint: [1.0, 1.0, 1.0, 1.0],
                    });
                }
            }
        }
        draws
    }
}

#[allow(clippy::too_many_arguments)]
fn step_driven_vehicle(
    v: &mut Vehicle,
    dt: f32,
    throttle: f32,
    brake: f32,
    steer: f32,
    handbrake: bool,
    terrain: &AegeanTerrain,
    layout: &CityLayout,
) {
    let throttle = throttle.clamp(0.0, 1.0);
    let brake = brake.clamp(0.0, 1.0);
    let steer = steer.clamp(-1.0, 1.0);

    let fwd = v.forward();
    let right = v.right();

    let mut v_fwd = v.vel[0] * fwd[0] + v.vel[2] * fwd[2];
    let mut v_lat = v.vel[0] * right[0] + v.vel[2] * right[2];

    let max_speed = match v.kind {
        VehicleKind::Coupe => 48.0,
        VehicleKind::Sedan => 44.0,
        VehicleKind::ClassicCar => 42.0,
    };
    let max_reverse = -14.0;

    // Speed-sensitive steering angle (radians).
    let speed_norm = (v_fwd.abs() / max_speed).clamp(0.0, 1.0);
    let max_steer = 0.56 - 0.32 * speed_norm.powf(0.8);
    let target_steer = steer * max_steer;
    let steer_rate = 10.0 * dt;
    v.steer_angle += (target_steer - v.steer_angle) * steer_rate.min(1.0);

    // Longitudinal acceleration, braking, reverse, drag, and rolling resistance.
    let mut long_accel = 0.0_f32;
    if throttle > 0.01 {
        let torque_curve = (1.0 - (v_fwd.max(0.0) / max_speed).powf(1.6)).max(0.0);
        long_accel += throttle * (17.5 * torque_curve + 1.4);
    }
    if brake > 0.01 {
        if v_fwd > 1.2 {
            long_accel -= brake * 26.0;
        } else {
            let rev_curve = (1.0 - (v_fwd.min(0.0) / max_reverse).clamp(0.0, 1.0)).max(0.0);
            long_accel -= brake * (9.5 * rev_curve + 0.5);
        }
    }
    if handbrake {
        long_accel -= v_fwd.signum() * 8.5 * (v_fwd.abs() / 4.0).clamp(0.0, 1.0);
    }

    // Slope gravity contribution from terrain normal.
    let n = terrain.normal_at(v.pos[0], v.pos[2]);
    let slope_fwd = n[0] * fwd[0] + n[2] * fwd[2];
    long_accel += slope_fwd * 12.0;

    // Aerodynamic drag + rolling resistance.
    let drag = 0.0022 * v_fwd * v_fwd.abs() + 0.38 * v_fwd;
    long_accel -= drag;

    let prev_v_fwd = v_fwd;
    v_fwd = (v_fwd + long_accel * dt).clamp(max_reverse, max_speed);
    if throttle < 0.01 && brake < 0.01 && v_fwd.abs() < 0.18 {
        v_fwd = 0.0;
    }

    // Yaw rate from bicycle kinematics + handbrake drift boost.
    let wheelbase = 2.65;
    let drift_yaw_boost = if handbrake && v_fwd.abs() > 4.0 {
        1.42
    } else {
        1.0
    };
    let steer_speed_factor = (v_fwd.abs() / 2.2).clamp(0.0, 1.0);
    let yaw_rate =
        -(v_fwd / wheelbase) * v.steer_angle.tan() * drift_yaw_boost * steer_speed_factor;
    v.yaw = wrap_angle(v.yaw + yaw_rate * dt);

    // Lateral tire grip (drastically reduced during handbrake drift).
    let lat_grip = if handbrake { 2.1 } else { 9.5 };
    v_lat *= (-lat_grip * dt).exp();
    if handbrake && v_fwd.abs() > 6.0 {
        v_lat += steer * v_fwd * 0.18 * dt * 6.0;
    }

    let new_fwd = v.forward();
    let new_right = v.right();
    v.vel[0] = new_fwd[0] * v_fwd + new_right[0] * v_lat;
    v.vel[2] = new_fwd[2] * v_fwd + new_right[2] * v_lat;

    // Integrate position with sliding/bounce collision against buildings & water.
    let nx = (v.pos[0] + v.vel[0] * dt).clamp(-WORLD_HALF_M + 35.0, WORLD_HALF_M - 35.0);
    let nz = (v.pos[2] + v.vel[2] * dt).clamp(-WORLD_HALF_M + 35.0, WORLD_HALF_M - 35.0);

    let blocked = |x: f32, z: f32| -> bool {
        let on_road = terrain.road_sdf(x, z) < 1.2;
        layout.is_blocked_for_actor(x, z, 2.0) || (!on_road && terrain.water_sdf(x, z) < 0.2)
    };

    if !blocked(nx, nz) {
        v.pos[0] = nx;
        v.pos[2] = nz;
    } else if !blocked(nx, v.pos[2]) {
        v.pos[0] = nx;
        v.vel[2] *= -0.32;
        v.vel[0] *= 0.82;
    } else if !blocked(v.pos[0], nz) {
        v.pos[2] = nz;
        v.vel[0] *= -0.32;
        v.vel[2] *= 0.82;
    } else {
        v.vel[0] *= -0.35;
        v.vel[2] *= -0.35;
    }

    let mut ground_y = terrain.height_at(v.pos[0], v.pos[2]);
    if terrain.road_sdf(v.pos[0], v.pos[2]) < 0.5 {
        ground_y += 0.52;
    }
    v.pos[1] = ground_y;
    v.vel[1] = 0.0;
    v.speed_mps = (v.vel[0] * v.vel[0] + v.vel[2] * v.vel[2]).sqrt();
    v.wheel_spin = (v.wheel_spin + v_fwd * dt / 0.34).rem_euclid(std::f32::consts::TAU);

    // Terrain normal alignment + dynamic suspension pitch/roll.
    let n_now = terrain.normal_at(v.pos[0], v.pos[2]);
    let nf = v.forward();
    let nr = v.right();
    let terrain_pitch = (-(n_now[0] * nf[0] + n_now[2] * nf[2]))
        .asin()
        .clamp(-0.45, 0.45);
    let terrain_roll = (n_now[0] * nr[0] + n_now[2] * nr[2])
        .asin()
        .clamp(-0.40, 0.40);

    let accel_actual = (v_fwd - prev_v_fwd) / dt.max(1e-4);
    let susp_pitch = (accel_actual * 0.0042).clamp(-0.075, 0.065);
    let lat_g = (yaw_rate * v_fwd).clamp(-16.0, 16.0);
    let susp_roll = (-lat_g * 0.0065).clamp(-0.11, 0.11);

    let target_pitch = terrain_pitch + susp_pitch;
    let target_roll = terrain_roll + susp_roll;
    let blend = (8.5 * dt).min(1.0);
    v.pitch += (target_pitch - v.pitch) * blend;
    v.roll += (target_roll - v.roll) * blend;
}

fn step_traffic_vehicle(
    v: &mut Vehicle,
    idx: usize,
    dt: f32,
    player_car_pos: Option<[f32; 3]>,
    all_positions: &[[f32; 3]],
    terrain: &AegeanTerrain,
) {
    // Deterministic cruise speed in 14..=22 m/s.
    let base_speed = 14.0 + ((idx * 37) % 9) as f32;
    let mut target_speed = base_speed;

    let fwd = v.forward();
    // Slow down smoothly if approaching the player vehicle.
    if let Some(ppos) = player_car_pos {
        let dx = ppos[0] - v.pos[0];
        let dz = ppos[2] - v.pos[2];
        let dist_sq = dx * dx + dz * dz;
        if dist_sq < 24.0 * 24.0 {
            let dist = dist_sq.sqrt();
            let ahead = (dx * fwd[0] + dz * fwd[2]) / dist.max(0.01);
            if ahead > 0.25 || dist < 7.5 {
                let factor = ((dist - 6.5) / 17.5).clamp(0.0, 1.0);
                target_speed = target_speed.min(base_speed * factor);
            }
        }
    }

    // Mild spacing from other traffic cars directly ahead.
    for (other_idx, &opos) in all_positions.iter().enumerate() {
        if other_idx == idx {
            continue;
        }
        let dx = opos[0] - v.pos[0];
        let dz = opos[2] - v.pos[2];
        let dist_sq = dx * dx + dz * dz;
        if dist_sq < 16.0 * 16.0 && dist_sq > 0.01 {
            let dist = dist_sq.sqrt();
            let ahead = (dx * fwd[0] + dz * fwd[2]) / dist;
            if ahead > 0.65 {
                let factor = ((dist - 6.0) / 10.0).clamp(0.1, 1.0);
                target_speed = target_speed.min(base_speed * factor);
            }
        }
    }

    let accel_blend = (3.5 * dt).min(1.0);
    v.speed_mps += (target_speed - v.speed_mps) * accel_blend;

    // Estimate local arc-length derivative ds/dt so speed in m/s is exact regardless of
    // how coastal_highway_point parameterizes its curve.
    let eps = 0.0005;
    let (p0, _) = terrain.coastal_highway_point(v.route_phase);
    let (p1, _) = terrain.coastal_highway_point(v.route_phase + eps);
    let ds = ((p1[0] - p0[0]).hypot(p1[2] - p0[2])) / eps;
    let d_phase = (v.speed_mps * dt) / ds.max(1.0);
    v.route_phase += d_phase;

    let (target_pos, route_yaw) = terrain.coastal_highway_point(v.route_phase);
    // Slight lane offset to the right of highway centerline.
    let lane_right = [-route_yaw.cos(), 0.0, route_yaw.sin()];
    let lane_offset = if idx % 2 == 0 { 2.6 } else { -2.6 };
    let desired_x = target_pos[0] + lane_right[0] * lane_offset;
    let desired_z = target_pos[2] + lane_right[2] * lane_offset;

    let prev_x = v.pos[0];
    let prev_z = v.pos[2];
    let pos_blend = (7.0 * dt).min(1.0);
    v.pos[0] += (desired_x - v.pos[0]) * pos_blend;
    v.pos[2] += (desired_z - v.pos[2]) * pos_blend;
    let mut ground_y = terrain.height_at(v.pos[0], v.pos[2]);
    if terrain.road_sdf(v.pos[0], v.pos[2]) < 0.5 {
        ground_y += 0.52;
    }
    v.pos[1] = ground_y;

    v.vel = [(v.pos[0] - prev_x) / dt, 0.0, (v.pos[2] - prev_z) / dt];

    let yaw_err = wrap_angle(route_yaw - v.yaw);
    v.yaw = wrap_angle(v.yaw + yaw_err * (6.0 * dt).min(1.0));
    v.steer_angle = (yaw_err * 0.6).clamp(-0.35, 0.35);

    let n = terrain.normal_at(v.pos[0], v.pos[2]);
    let nf = v.forward();
    let nr = v.right();
    let target_pitch = (-(n[0] * nf[0] + n[2] * nf[2])).asin().clamp(-0.4, 0.4);
    let target_roll = (n[0] * nr[0] + n[2] * nr[2]).asin().clamp(-0.35, 0.35);
    let rot_blend = (6.0 * dt).min(1.0);
    v.pitch += (target_pitch - v.pitch) * rot_blend;
    v.roll += (target_roll - v.roll) * rot_blend;
    v.wheel_spin = (v.wheel_spin + v.speed_mps * dt / 0.34).rem_euclid(std::f32::consts::TAU);
}

fn step_parked_vehicle(v: &mut Vehicle, dt: f32, terrain: &AegeanTerrain, layout: &CityLayout) {
    if v.speed_mps > 0.05 {
        let damp = (-4.5 * dt).exp();
        v.vel[0] *= damp;
        v.vel[2] *= damp;
        let nx = v.pos[0] + v.vel[0] * dt;
        let nz = v.pos[2] + v.vel[2] * dt;
        if !layout.is_blocked_for_actor(nx, nz, 2.1) && terrain.water_sdf(nx, nz) >= 0.5 {
            v.pos[0] = nx;
            v.pos[2] = nz;
        } else {
            v.vel[0] = 0.0;
            v.vel[2] = 0.0;
        }
        v.speed_mps = (v.vel[0] * v.vel[0] + v.vel[2] * v.vel[2]).sqrt();
        v.wheel_spin = (v.wheel_spin + v.speed_mps * dt / 0.34).rem_euclid(std::f32::consts::TAU);
    } else {
        v.vel = [0.0; 3];
        v.speed_mps = 0.0;
    }

    let mut ground_y = terrain.height_at(v.pos[0], v.pos[2]);
    if terrain.road_sdf(v.pos[0], v.pos[2]) < 0.5 {
        ground_y += 0.52;
    }
    v.pos[1] = ground_y;
    let n = terrain.normal_at(v.pos[0], v.pos[2]);
    let nf = v.forward();
    let nr = v.right();
    v.pitch = (-(n[0] * nf[0] + n[2] * nf[2])).asin().clamp(-0.4, 0.4);
    v.roll = (n[0] * nr[0] + n[2] * nr[2]).asin().clamp(-0.35, 0.35);
}

// ============================================================================
// GLB Loader (raingame & suprasurfer .glb assets -> normalized WorldVertex DynamicMeshData)
// ============================================================================

fn load_glb_mesh(
    path: &str,
    target_extent: f32,
    by_height: bool,
    rotate_180_y: bool,
    fallback_mat: u32,
) -> Option<DynamicMeshData> {
    let bytes = std::fs::read(path).ok()?;
    let gltf = foreplay_assets::parse_gltf_from_slice_checked(&bytes).ok()?;
    let blob = gltf.blob.as_deref();

    // Decode embedded base-color textures once per GLB so characters, yachts & trees get real colors.
    let decoded_images: Vec<Option<image::RgbaImage>> = gltf
        .images()
        .map(|img| match img.source() {
            gltf::image::Source::View { view, .. } => {
                let b = blob?;
                let start = view.offset();
                let end = start.checked_add(view.length())?;
                let slice = b.get(start..end)?;
                image::load_from_memory(slice).ok().map(|im| im.to_rgba8())
            }
            gltf::image::Source::Uri { .. } => None,
        })
        .collect();

    let mut raw_positions: Vec<[f32; 3]> = Vec::new();
    let mut raw_normals: Vec<[f32; 3]> = Vec::new();
    let mut raw_colors: Vec<[f32; 3]> = Vec::new();
    let mut raw_mats: Vec<u32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let scenes: Vec<gltf::Scene<'_>> = if let Some(default_scene) = gltf.default_scene() {
        vec![default_scene]
    } else {
        gltf.scenes().collect()
    };

    let identity = mat4_identity();
    for scene in scenes {
        for node in scene.nodes() {
            collect_gltf_node(
                &node,
                &identity,
                blob,
                &decoded_images,
                path,
                fallback_mat,
                &mut raw_positions,
                &mut raw_normals,
                &mut raw_colors,
                &mut raw_mats,
                &mut indices,
            );
        }
    }

    if raw_positions.is_empty() || indices.len() < 3 {
        return None;
    }

    // Compute initial AABB.
    let (mut min_p, mut max_p) = compute_aabb(&raw_positions);

    if !by_height {
        let extent_x = max_p[0] - min_p[0];
        let extent_z = max_p[2] - min_p[2];

        // If the vehicle/boat's longest horizontal axis is X instead of Z, rotate +90° around Y.
        if extent_x > extent_z * 1.15 {
            for p in &mut raw_positions {
                let x = p[0];
                let z = p[2];
                p[0] = z;
                p[2] = -x;
            }
            for n in &mut raw_normals {
                let x = n[0];
                let z = n[2];
                n[0] = z;
                n[2] = -x;
            }
            let (a, b) = compute_aabb(&raw_positions);
            min_p = a;
            max_p = b;
        }
    }

    let ref_extent = if by_height {
        (max_p[1] - min_p[1]).max(1e-4)
    } else {
        (max_p[2] - min_p[2]).max(1e-4)
    };
    let scale = target_extent / ref_extent;
    let center_x = 0.5 * (min_p[0] + max_p[0]);
    let center_z = 0.5 * (min_p[2] + max_p[2]);
    let min_y = min_p[1];
    let height_y = ((max_p[1] - min_p[1]) * scale).max(0.5);

    let mut vertices = Vec::with_capacity(raw_positions.len());
    for i in 0..raw_positions.len() {
        let p = raw_positions[i];
        let (pos, n) = if rotate_180_y {
            (
                [
                    -(p[0] - center_x) * scale,
                    (p[1] - min_y) * scale,
                    -(p[2] - center_z) * scale,
                ],
                normalize3([-raw_normals[i][0], raw_normals[i][1], -raw_normals[i][2]]),
            )
        } else {
            (
                [
                    (p[0] - center_x) * scale,
                    (p[1] - min_y) * scale,
                    (p[2] - center_z) * scale,
                ],
                normalize3(raw_normals[i]),
            )
        };
        let ao = (0.48 + 0.52 * (pos[1] / height_y).clamp(0.0, 1.0)).clamp(0.35, 1.0);
        let seed = ((i as f32) * 0.0137).fract();
        vertices.push(WorldVertex::new(
            pos,
            n,
            raw_colors[i],
            raw_mats[i],
            ao,
            seed,
        ));
    }

    Some(DynamicMeshData { vertices, indices })
}

#[allow(clippy::too_many_arguments)]
fn collect_gltf_node(
    node: &gltf::Node<'_>,
    parent_mat: &[[f32; 4]; 4],
    blob: Option<&[u8]>,
    decoded_images: &[Option<image::RgbaImage>],
    path: &str,
    fallback_mat: u32,
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    colors: &mut Vec<[f32; 3]>,
    mats: &mut Vec<u32>,
    indices: &mut Vec<u32>,
) {
    let local = node.transform().matrix();
    let world = mat4_mul(parent_mat, &local);

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            let mode = prim.mode();
            if !matches!(
                mode,
                gltf::mesh::Mode::Triangles
                    | gltf::mesh::Mode::TriangleStrip
                    | gltf::mesh::Mode::TriangleFan
            ) {
                continue;
            }

            let reader = prim.reader(|buffer| match buffer.source() {
                gltf::buffer::Source::Bin => blob,
                gltf::buffer::Source::Uri(_) => None,
            });

            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let local_positions: Vec<[f32; 3]> = pos_iter.collect();
            if local_positions.is_empty() {
                continue;
            }

            let local_normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|it| it.collect());
            let local_uvs: Option<Vec<[f32; 2]>> =
                reader.read_tex_coords(0).map(|tc| tc.into_f32().collect());
            let prim_indices: Vec<u32> = if let Some(idx_reader) = reader.read_indices() {
                idx_reader.into_u32().collect()
            } else {
                (0..local_positions.len() as u32).collect()
            };

            let tri_indices = expand_to_triangles(mode, &prim_indices);
            if tri_indices.len() < 3 {
                continue;
            }

            let mat = prim.material();
            let (mat_id, fallback_rgb) = classify_gltf_material(&mat, path, fallback_mat);
            let tex_img = mat
                .pbr_metallic_roughness()
                .base_color_texture()
                .and_then(|info| decoded_images.get(info.texture().source().index()))
                .and_then(|opt| opt.as_ref());
            let factor = mat.pbr_metallic_roughness().base_color_factor();

            let base_vert = positions.len() as u32;
            let normal_mat = mat3_cofactor(&world);

            for (vi, &lp) in local_positions.iter().enumerate() {
                let wp = mat4_transform_point(&world, lp);
                let wn = if let Some(ref lns) = local_normals {
                    let ln = lns.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                    normalize3(mat3_mul_vec(&normal_mat, ln))
                } else {
                    [0.0, 1.0, 0.0]
                };
                let v_rgb = if let (Some(img), Some(uvs)) = (tex_img, local_uvs.as_ref()) {
                    let uv = uvs.get(vi).copied().unwrap_or([0.5, 0.5]);
                    let w = img.width().max(1);
                    let h = img.height().max(1);
                    let px = ((uv[0].rem_euclid(1.0) * (w - 1) as f32).round() as u32).min(w - 1);
                    let py = ((uv[1].rem_euclid(1.0) * (h - 1) as f32).round() as u32).min(h - 1);
                    let p = img.get_pixel(px, py).0;
                    [
                        (f32::from(p[0]) / 255.0).powf(2.2) * factor[0],
                        (f32::from(p[1]) / 255.0).powf(2.2) * factor[1],
                        (f32::from(p[2]) / 255.0).powf(2.2) * factor[2],
                    ]
                } else {
                    fallback_rgb
                };
                positions.push(wp);
                normals.push(wn);
                colors.push(v_rgb);
                mats.push(mat_id);
            }

            // If normals were missing, compute flat face normals accumulated onto vertices.
            if local_normals.is_none() {
                for tri in tri_indices.chunks_exact(3) {
                    let i0 = (base_vert + tri[0]) as usize;
                    let i1 = (base_vert + tri[1]) as usize;
                    let i2 = (base_vert + tri[2]) as usize;
                    if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
                        let e1 = sub3(positions[i1], positions[i0]);
                        let e2 = sub3(positions[i2], positions[i0]);
                        let fnrm = normalize3(cross3(e1, e2));
                        normals[i0] = fnrm;
                        normals[i1] = fnrm;
                        normals[i2] = fnrm;
                    }
                }
            }

            for idx in tri_indices {
                if (idx as usize) < local_positions.len() {
                    indices.push(base_vert + idx);
                }
            }
        }
    }

    for child in node.children() {
        collect_gltf_node(
            &child,
            &world,
            blob,
            decoded_images,
            path,
            fallback_mat,
            positions,
            normals,
            colors,
            mats,
            indices,
        );
    }
}

fn expand_to_triangles(mode: gltf::mesh::Mode, src: &[u32]) -> Vec<u32> {
    match mode {
        gltf::mesh::Mode::Triangles => src.to_vec(),
        gltf::mesh::Mode::TriangleStrip => {
            let mut out = Vec::new();
            for i in 0..src.len().saturating_sub(2) {
                if i % 2 == 0 {
                    out.extend_from_slice(&[src[i], src[i + 1], src[i + 2]]);
                } else {
                    out.extend_from_slice(&[src[i], src[i + 2], src[i + 1]]);
                }
            }
            out
        }
        gltf::mesh::Mode::TriangleFan => {
            let mut out = Vec::new();
            for i in 1..src.len().saturating_sub(1) {
                out.extend_from_slice(&[src[0], src[i], src[i + 1]]);
            }
            out
        }
        _ => Vec::new(),
    }
}

fn classify_gltf_material(
    mat: &gltf::Material<'_>,
    path: &str,
    fallback_mat: u32,
) -> (u32, [f32; 3]) {
    let pbr = mat.pbr_metallic_roughness();
    let base = pbr.base_color_factor();
    let metallic = pbr.metallic_factor();
    let roughness = pbr.roughness_factor();
    let has_tex = pbr.base_color_texture().is_some();
    let is_white_factor = base[0] > 0.96 && base[1] > 0.96 && base[2] > 0.96 && base[3] > 0.96;
    let name = mat.name().unwrap_or("").to_ascii_lowercase();
    let path_lower = path.to_ascii_lowercase();

    let luma = 0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2];

    if mat.alpha_mode() == gltf::material::AlphaMode::Blend
        || base[3] < 0.85
        || name.contains("glass")
        || name.contains("window")
        || name.contains("windshield")
        || name.contains("windscreen")
    {
        return (MAT_CAR_GLASS, [0.16, 0.24, 0.32]);
    }

    if name.contains("tire")
        || name.contains("tyre")
        || name.contains("rubber")
        || (luma < 0.11 && roughness > 0.65 && metallic < 0.25 && !has_tex)
    {
        return (MAT_CAR_TIRE, [0.11, 0.11, 0.12]);
    }

    if name.contains("bark")
        || name.contains("trunk")
        || name.contains("wood")
        || name.contains("teak")
        || name.contains("timber")
    {
        let c = if name.contains("teak") || name.contains("deck") {
            [0.48, 0.32, 0.19]
        } else {
            [0.34, 0.23, 0.14]
        };
        return (MAT_WOOD, c);
    }

    if name.contains("leaf")
        || name.contains("leaves")
        || name.contains("foliage")
        || name.contains("fern")
        || name.contains("shrub")
        || name.contains("frond")
        || name.contains("palm")
        || fallback_mat == MAT_FOLIAGE_OLIVE
        || fallback_mat == MAT_FOLIAGE_CYPRESS
        || path_lower.contains("tree")
        || path_lower.contains("shrub")
    {
        if fallback_mat == MAT_FOLIAGE_CYPRESS {
            let c = if has_tex && is_white_factor {
                [0.15, 0.28, 0.14]
            } else {
                [
                    base[0] * 0.22 + 0.08,
                    base[1] * 0.32 + 0.14,
                    base[2] * 0.16 + 0.06,
                ]
            };
            return (MAT_FOLIAGE_CYPRESS, c);
        }
        let c = if has_tex && is_white_factor {
            [0.24, 0.36, 0.18]
        } else {
            [
                base[0] * 0.28 + 0.10,
                base[1] * 0.38 + 0.14,
                base[2] * 0.20 + 0.07,
            ]
        };
        return (MAT_FOLIAGE_OLIVE, c);
    }

    if name.contains("hull")
        || name.contains("deck")
        || name.contains("boat")
        || name.contains("yacht")
        || fallback_mat == MAT_WOOD
    {
        if name.contains("deck") || name.contains("teak") {
            return (MAT_WOOD, [0.50, 0.34, 0.20]);
        }
        if name.contains("hull") || (has_tex && is_white_factor) {
            return (MAT_PLASTER, [0.94, 0.94, 0.92]);
        }
        return (
            MAT_WOOD,
            [base[0].max(0.22), base[1].max(0.20), base[2].max(0.16)],
        );
    }

    if fallback_mat == MAT_SKIN_CLOTH {
        if name.contains("skin") || name.contains("face") || name.contains("head") {
            return (MAT_SKIN_CLOTH, [0.84, 0.66, 0.52]);
        }
        if has_tex && is_white_factor {
            return (MAT_SKIN_CLOTH, [0.28, 0.42, 0.58]);
        }
        return (
            MAT_SKIN_CLOTH,
            [base[0].max(0.20), base[1].max(0.20), base[2].max(0.20)],
        );
    }

    if name.contains("chrome")
        || name.contains("metal")
        || name.contains("rim")
        || name.contains("alloy")
        || name.contains("grill")
        || name.contains("exhaust")
        || name.contains("mirror")
        || name.contains("headlight")
        || name.contains("taillight")
        || name.contains("lamp")
        || metallic > 0.55
    {
        let c = [base[0].max(0.25), base[1].max(0.25), base[2].max(0.25)];
        return (MAT_CAR_METAL, c);
    }

    // Car body paint: keep luminance neutral-high so per-instance DynamicMeshDraw.tint
    // gives crisp Mediterranean colors without multiplying into dark mud.
    let neutral = (0.78 + 0.22 * luma.clamp(0.0, 1.0)).clamp(0.78, 1.0);
    (MAT_CAR_PAINT, [neutral, neutral, neutral])
}

// ============================================================================
// Procedural Mediterranean GT Fallback Mesh & 3P Player Avatar Mesh
// ============================================================================

fn build_procedural_car(kind: VehicleKind) -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let (body_len, body_w, cabin_h, hood_h) = match kind {
        VehicleKind::Sedan => (4.45_f32, 1.84_f32, 1.42_f32, 0.82_f32),
        VehicleKind::Coupe => (4.35, 1.88, 1.28, 0.76),
        VehicleKind::ClassicCar => (4.40, 1.76, 1.38, 0.84),
    };
    let hl = body_len * 0.5;
    let hw = body_w * 0.5;

    let paint = [0.94, 0.94, 0.94];
    let trim = [0.18, 0.19, 0.22];
    let chrome = [0.82, 0.84, 0.88];
    let glass = [0.14, 0.22, 0.30];
    let headlight = [0.98, 0.95, 0.82];
    let taillight = [0.92, 0.14, 0.12];
    let tire = [0.10, 0.10, 0.11];

    // Lower sculpted chassis tub & wedge nose.
    b.push_box(
        [0.0, 0.44, 0.0],
        [body_w, 0.44, body_len * 0.94],
        paint,
        MAT_CAR_PAINT,
    );
    // Tapered hood & front fascia.
    b.push_tapered_box(
        [0.0, 0.66, hl * 0.48],
        [body_w * 0.96, hood_h - 0.50, body_len * 0.44],
        0.90,
        paint,
        MAT_CAR_PAINT,
    );
    // Rear deck / trunk.
    b.push_tapered_box(
        [0.0, 0.70, -hl * 0.62],
        [body_w * 0.94, 0.30, body_len * 0.30],
        0.92,
        paint,
        MAT_CAR_PAINT,
    );

    // Cabin glasshouse + painted roof cap.
    let cabin_z = match kind {
        VehicleKind::Coupe => -0.22,
        VehicleKind::Sedan => -0.10,
        VehicleKind::ClassicCar => -0.18,
    };
    let cabin_len = match kind {
        VehicleKind::Coupe => body_len * 0.44,
        VehicleKind::Sedan => body_len * 0.50,
        VehicleKind::ClassicCar => body_len * 0.46,
    };
    b.push_tapered_box(
        [0.0, hood_h + (cabin_h - hood_h) * 0.45, cabin_z],
        [body_w * 0.84, cabin_h - hood_h, cabin_len],
        0.74,
        glass,
        MAT_CAR_GLASS,
    );
    b.push_box(
        [0.0, cabin_h - 0.03, cabin_z - 0.04],
        [body_w * 0.64, 0.07, cabin_len * 0.70],
        paint,
        MAT_CAR_PAINT,
    );

    // Front & rear bumpers, grille, headlights, taillights.
    b.push_box(
        [0.0, 0.30, hl * 0.98],
        [body_w * 0.94, 0.22, 0.16],
        trim,
        MAT_CAR_METAL,
    );
    b.push_box(
        [0.0, 0.32, -hl * 0.98],
        [body_w * 0.94, 0.22, 0.16],
        trim,
        MAT_CAR_METAL,
    );
    b.push_box(
        [0.0, 0.48, hl * 0.98],
        [body_w * 0.54, 0.16, 0.08],
        chrome,
        MAT_CAR_METAL,
    );

    for side in [-1.0_f32, 1.0] {
        // Headlights
        b.push_box(
            [side * hw * 0.68, 0.58, hl * 0.96],
            [0.32, 0.13, 0.10],
            headlight,
            MAT_CAR_METAL,
        );
        // Taillights
        b.push_box(
            [side * hw * 0.68, 0.62, -hl * 0.96],
            [0.36, 0.13, 0.10],
            taillight,
            MAT_CAR_METAL,
        );
        // Side mirrors
        b.push_box(
            [
                side * (hw + 0.09),
                hood_h + 0.12,
                cabin_z + cabin_len * 0.34,
            ],
            [0.16, 0.09, 0.12],
            paint,
            MAT_CAR_PAINT,
        );
        // Sculpted wheel arch flares
        for axle_z in [hl * 0.60, -hl * 0.60] {
            b.push_box(
                [side * (hw + 0.02), 0.58, axle_z],
                [0.08, 0.20, 0.78],
                paint,
                MAT_CAR_PAINT,
            );
        }
    }

    // Four wheels (rubber tire + alloy rim).
    let wheel_r = 0.35;
    let wheel_w = 0.24;
    for side in [-1.0_f32, 1.0] {
        for axle_z in [hl * 0.60, -hl * 0.60] {
            let wx = side * (hw - 0.05);
            b.push_wheel(
                [wx, wheel_r, axle_z],
                wheel_r,
                wheel_w,
                14,
                tire,
                MAT_CAR_TIRE,
            );
            b.push_wheel(
                [wx + side * 0.02, wheel_r, axle_z],
                wheel_r * 0.58,
                wheel_w * 0.92,
                10,
                chrome,
                MAT_CAR_METAL,
            );
        }
    }

    b.finish()
}

fn build_procedural_avatar() -> DynamicMeshData {
    let mut b = MeshBuilder::new();

    let skin = [0.84, 0.66, 0.52];
    let hair = [0.16, 0.12, 0.10];
    let tunic = [0.92, 0.89, 0.82]; // Mediterranean linen shirt
    let jacket = [0.18, 0.34, 0.52]; // Aegean navy overshirt/vest
    let trousers = [0.24, 0.26, 0.30];
    let boots = [0.26, 0.17, 0.12];
    let pack = [0.56, 0.36, 0.20];

    // Boots & legs (standing cleanly at y = 0.0)
    for side in [-1.0_f32, 1.0] {
        b.push_box(
            [side * 0.11, 0.06, 0.03],
            [0.11, 0.12, 0.22],
            boots,
            MAT_SKIN_CLOTH,
        );
        b.push_box(
            [side * 0.11, 0.48, 0.0],
            [0.13, 0.72, 0.15],
            trousers,
            MAT_SKIN_CLOTH,
        );
    }

    // Pelvis / belt
    b.push_box(
        [0.0, 0.88, 0.0],
        [0.34, 0.14, 0.20],
        trousers,
        MAT_SKIN_CLOTH,
    );
    // Torso (linen + navy vest accent)
    b.push_tapered_box(
        [0.0, 1.18, 0.0],
        [0.40, 0.50, 0.23],
        1.08,
        tunic,
        MAT_SKIN_CLOTH,
    );
    b.push_box(
        [0.0, 1.19, -0.01],
        [0.42, 0.44, 0.21],
        jacket,
        MAT_SKIN_CLOTH,
    );

    // Travel satchel / daypack on back (`-Z`)
    b.push_box([0.0, 1.18, -0.18], [0.28, 0.36, 0.14], pack, MAT_SKIN_CLOTH);

    // Shoulders, arms, and hands
    for side in [-1.0_f32, 1.0] {
        b.push_box(
            [side * 0.27, 1.30, 0.0],
            [0.12, 0.24, 0.13],
            tunic,
            MAT_SKIN_CLOTH,
        );
        b.push_box(
            [side * 0.28, 1.02, 0.02],
            [0.10, 0.34, 0.11],
            skin,
            MAT_SKIN_CLOTH,
        );
    }

    // Neck, head & hair cap
    b.push_box([0.0, 1.48, 0.0], [0.11, 0.10, 0.11], skin, MAT_SKIN_CLOTH);
    b.push_tapered_box(
        [0.0, 1.63, 0.01],
        [0.21, 0.24, 0.22],
        0.92,
        skin,
        MAT_SKIN_CLOTH,
    );
    b.push_box([0.0, 1.72, -0.01], [0.22, 0.10, 0.23], hair, MAT_SKIN_CLOTH);

    b.finish()
}

/// Builds a detailed 16-segment tire + metallic 5-spoke rim centered at `[0, 0, 0]` (`MESH_ID_WHEEL`).
fn build_procedural_wheel() -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let tire_rgb = [0.10, 0.10, 0.11];
    let rim_rgb = [0.80, 0.83, 0.88];
    let hub_rgb = [0.24, 0.26, 0.30];

    let radius = 0.34_f32;
    let width = 0.24_f32;

    // 16-segment rubber tire.
    b.push_wheel([0.0, 0.0, 0.0], radius, width, 16, tire_rgb, MAT_CAR_TIRE);
    // Outer metallic rim barrel / lip.
    b.push_wheel(
        [0.0, 0.0, 0.0],
        0.215,
        width + 0.012,
        16,
        hub_rgb,
        MAT_CAR_METAL,
    );
    // Central lug hub.
    b.push_wheel(
        [0.0, 0.0, 0.0],
        0.072,
        width + 0.024,
        10,
        rim_rgb,
        MAT_CAR_METAL,
    );

    // 5 metallic spokes radiating around the X axle.
    for i in 0..5 {
        let angle = i as f32 * (std::f32::consts::TAU / 5.0);
        b.push_wheel_spoke(
            angle,
            0.055,
            0.21,
            width + 0.018,
            0.038,
            rim_rgb,
            MAT_CAR_METAL,
        );
    }

    b.finish()
}

/// Builds a stylized Mediterranean resident silhouette (`MESH_ID_PEDESTRIAN`) standing at `y = 0.0`.
fn build_procedural_pedestrian() -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let skin = [0.82, 0.64, 0.50];
    let hair = [0.18, 0.13, 0.10];
    let tunic = [0.94, 0.92, 0.88];
    let trousers = [0.36, 0.34, 0.30];
    let sandals = [0.34, 0.22, 0.14];

    // Feet & legs.
    for side in [-1.0_f32, 1.0] {
        b.push_box(
            [side * 0.10, 0.045, 0.02],
            [0.10, 0.09, 0.20],
            sandals,
            MAT_SKIN_CLOTH,
        );
        b.push_box(
            [side * 0.10, 0.44, 0.0],
            [0.12, 0.70, 0.14],
            trousers,
            MAT_SKIN_CLOTH,
        );
    }

    // Tunic / linen shirt torso.
    b.push_tapered_box(
        [0.0, 1.06, 0.0],
        [0.38, 0.56, 0.22],
        0.95,
        tunic,
        MAT_SKIN_CLOTH,
    );

    // Arms.
    for side in [-1.0_f32, 1.0] {
        b.push_box(
            [side * 0.25, 1.20, 0.0],
            [0.10, 0.26, 0.11],
            tunic,
            MAT_SKIN_CLOTH,
        );
        b.push_box(
            [side * 0.25, 0.94, 0.02],
            [0.09, 0.28, 0.10],
            skin,
            MAT_SKIN_CLOTH,
        );
    }

    // Neck, head & Mediterranean hair.
    b.push_box([0.0, 1.39, 0.0], [0.10, 0.09, 0.10], skin, MAT_SKIN_CLOTH);
    b.push_tapered_box(
        [0.0, 1.54, 0.01],
        [0.20, 0.22, 0.21],
        0.90,
        skin,
        MAT_SKIN_CLOTH,
    );
    b.push_box([0.0, 1.63, -0.01], [0.21, 0.09, 0.22], hair, MAT_SKIN_CLOTH);

    b.finish()
}

fn build_procedural_yacht() -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let hull = [0.94, 0.94, 0.92];
    let teak = [0.50, 0.34, 0.20];
    let glass = [0.16, 0.24, 0.32];
    b.push_tapered_box([0.0, 0.85, 0.0], [3.6, 1.7, 14.5], 0.85, hull, MAT_PLASTER);
    b.push_box([0.0, 1.75, -0.5], [3.1, 0.18, 11.5], teak, MAT_WOOD);
    b.push_tapered_box([0.0, 2.75, -0.8], [2.4, 1.8, 6.2], 0.88, hull, MAT_PLASTER);
    b.push_box([0.0, 2.85, 1.9], [2.2, 0.9, 1.2], glass, MAT_CAR_GLASS);
    b.finish()
}

fn build_procedural_boat() -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let hull = [0.92, 0.90, 0.86];
    let wood = [0.46, 0.30, 0.17];
    b.push_tapered_box([0.0, 0.65, 0.0], [2.8, 1.3, 9.5], 0.82, hull, MAT_PLASTER);
    b.push_box([0.0, 1.32, -0.4], [2.3, 0.14, 7.6], wood, MAT_WOOD);
    b.push_box([0.0, 1.85, -1.2], [1.7, 1.0, 2.4], hull, MAT_PLASTER);
    b.finish()
}

fn build_procedural_tree_olive() -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let bark = [0.34, 0.23, 0.14];
    let leaf = [0.24, 0.36, 0.18];
    b.push_tapered_box([0.0, 2.8, 0.0], [0.9, 5.6, 0.9], 0.65, bark, MAT_WOOD);
    b.push_tapered_box(
        [0.0, 7.5, 0.0],
        [6.4, 5.2, 6.4],
        0.82,
        leaf,
        MAT_FOLIAGE_OLIVE,
    );
    b.push_tapered_box(
        [0.8, 10.2, -0.4],
        [4.4, 3.6, 4.4],
        0.72,
        leaf,
        MAT_FOLIAGE_OLIVE,
    );
    b.finish()
}

fn build_procedural_tree_cypress() -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let bark = [0.30, 0.20, 0.12];
    let leaf = [0.15, 0.28, 0.14];
    b.push_tapered_box([0.0, 1.8, 0.0], [0.6, 3.6, 0.6], 0.75, bark, MAT_WOOD);
    b.push_tapered_box(
        [0.0, 6.8, 0.0],
        [2.4, 8.8, 2.4],
        0.38,
        leaf,
        MAT_FOLIAGE_CYPRESS,
    );
    b.finish()
}

fn build_procedural_shrub() -> DynamicMeshData {
    let mut b = MeshBuilder::new();
    let leaf = [0.24, 0.36, 0.18];
    b.push_tapered_box(
        [0.0, 0.75, 0.0],
        [1.9, 1.5, 1.9],
        0.68,
        leaf,
        MAT_FOLIAGE_OLIVE,
    );
    b.finish()
}

struct MeshBuilder {
    vertices: Vec<WorldVertex>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn finish(self) -> DynamicMeshData {
        DynamicMeshData {
            vertices: self.vertices,
            indices: self.indices,
        }
    }

    fn push_quad(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
        rgb: [f32; 3],
        mat_id: u32,
    ) {
        let n = normalize3(cross3(sub3(p1, p0), sub3(p2, p0)));
        let base = self.vertices.len() as u32;
        for (i, p) in [p0, p1, p2, p3].into_iter().enumerate() {
            let ao = (0.55 + 0.45 * (p[1] / 1.6).clamp(0.0, 1.0)).clamp(0.4, 1.0);
            self.vertices.push(WorldVertex::new(
                p,
                n,
                rgb,
                mat_id,
                ao,
                ((base as usize + i) as f32 * 0.031).fract(),
            ));
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn push_box(&mut self, center: [f32; 3], size: [f32; 3], rgb: [f32; 3], mat_id: u32) {
        self.push_tapered_box(center, size, 1.0, rgb, mat_id);
    }

    fn push_tapered_box(
        &mut self,
        center: [f32; 3],
        size: [f32; 3],
        top_scale: f32,
        rgb: [f32; 3],
        mat_id: u32,
    ) {
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let tx = hx * top_scale;
        let tz = hz * top_scale;
        let [cx, cy, cz] = center;

        let b0 = [cx - hx, cy - hy, cz - hz];
        let b1 = [cx + hx, cy - hy, cz - hz];
        let b2 = [cx + hx, cy - hy, cz + hz];
        let b3 = [cx - hx, cy - hy, cz + hz];

        let t0 = [cx - tx, cy + hy, cz - tz];
        let t1 = [cx + tx, cy + hy, cz - tz];
        let t2 = [cx + tx, cy + hy, cz + tz];
        let t3 = [cx - tx, cy + hy, cz + tz];

        // +Y top, -Y bottom, +Z front, -Z back, +X left, -X right
        self.push_quad(t0, t3, t2, t1, rgb, mat_id);
        self.push_quad(b0, b1, b2, b3, rgb, mat_id);
        self.push_quad(b3, b2, t2, t3, rgb, mat_id);
        self.push_quad(b1, b0, t0, t1, rgb, mat_id);
        self.push_quad(b2, b1, t1, t2, rgb, mat_id);
        self.push_quad(b0, b3, t3, t0, rgb, mat_id);
    }

    fn push_wheel(
        &mut self,
        center: [f32; 3],
        radius: f32,
        width: f32,
        segments: usize,
        rgb: [f32; 3],
        mat_id: u32,
    ) {
        let [cx, cy, cz] = center;
        let hw = width * 0.5;
        let segs = segments.max(6);
        let step = std::f32::consts::TAU / segs as f32;

        for i in 0..segs {
            let a0 = i as f32 * step;
            let a1 = (i + 1) as f32 * step;
            let y0 = cy + a0.sin() * radius;
            let z0 = cz + a0.cos() * radius;
            let y1 = cy + a1.sin() * radius;
            let z1 = cz + a1.cos() * radius;

            // Tread quad around X axis
            self.push_quad(
                [cx - hw, y0, z0],
                [cx + hw, y0, z0],
                [cx + hw, y1, z1],
                [cx - hw, y1, z1],
                rgb,
                mat_id,
            );

            // Sidewall caps (+X and -X)
            let base = self.vertices.len() as u32;
            let c_pos = [cx + hw, cy, cz];
            let p0 = [cx + hw, y0, z0];
            let p1 = [cx + hw, y1, z1];
            for p in [c_pos, p0, p1] {
                self.vertices
                    .push(WorldVertex::new(p, [1.0, 0.0, 0.0], rgb, mat_id, 0.72, 0.1));
            }
            self.indices.extend_from_slice(&[base, base + 1, base + 2]);

            let base2 = self.vertices.len() as u32;
            let c_neg = [cx - hw, cy, cz];
            let q0 = [cx - hw, y1, z1];
            let q1 = [cx - hw, y0, z0];
            for p in [c_neg, q0, q1] {
                self.vertices.push(WorldVertex::new(
                    p,
                    [-1.0, 0.0, 0.0],
                    rgb,
                    mat_id,
                    0.72,
                    0.2,
                ));
            }
            self.indices
                .extend_from_slice(&[base2, base2 + 1, base2 + 2]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_wheel_spoke(
        &mut self,
        angle: f32,
        r_inner: f32,
        r_outer: f32,
        width: f32,
        thickness: f32,
        rgb: [f32; 3],
        mat_id: u32,
    ) {
        let hw = width * 0.5;
        let ht = thickness * 0.5;
        let (sa, ca) = angle.sin_cos();
        let rot = |y: f32, z: f32| -> [f32; 3] { [0.0, y * ca - z * sa, y * sa + z * ca] };
        let pt = |x: f32, y: f32, z: f32| -> [f32; 3] {
            let r = rot(y, z);
            [x, r[1], r[2]]
        };

        let b0 = pt(-hw, r_inner, -ht);
        let b1 = pt(hw, r_inner, -ht);
        let b2 = pt(hw, r_inner, ht);
        let b3 = pt(-hw, r_inner, ht);

        let t0 = pt(-hw, r_outer, -ht);
        let t1 = pt(hw, r_outer, -ht);
        let t2 = pt(hw, r_outer, ht);
        let t3 = pt(-hw, r_outer, ht);

        self.push_quad(t0, t3, t2, t1, rgb, mat_id);
        self.push_quad(b0, b1, b2, b3, rgb, mat_id);
        self.push_quad(b3, b2, t2, t3, rgb, mat_id);
        self.push_quad(b1, b0, t0, t1, rgb, mat_id);
        self.push_quad(b2, b1, t1, t2, rgb, mat_id);
        self.push_quad(b0, b3, t3, t0, rgb, mat_id);
    }
}

// ============================================================================
// Pure-Rust Linear Algebra Helpers (Zero unsafe, zero external bloat)
// ============================================================================

/// Local wheel transform: `T(offset) * R_y(steer_yaw) * R_x(spin_x)` in column-major order.
fn compose_wheel_matrix(offset: [f32; 3], steer_yaw: f32, spin_x: f32) -> [[f32; 4]; 4] {
    let (sy, cy) = steer_yaw.sin_cos();
    let (sx, cx) = spin_x.sin_cos();

    // R = R_y(steer_yaw) * R_x(spin_x)
    [
        [cy, 0.0, -sy, 0.0],
        [sy * sx, cx, cy * sx, 0.0],
        [sy * cx, -sx, cy * cx, 0.0],
        [offset[0], offset[1], offset[2], 1.0],
    ]
}

pub(crate) fn compose_trs_matrix(pos: [f32; 3], yaw: f32, pitch: f32, roll: f32) -> [[f32; 4]; 4] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = (-pitch).sin_cos();
    let (sr, cr) = roll.sin_cos();

    // R = R_y(yaw) * R_x(-pitch) * R_z(roll), column-major.
    let m00 = cy * cr + sy * sp * sr;
    let m10 = cp * sr;
    let m20 = -sy * cr + cy * sp * sr;

    let m01 = -cy * sr + sy * sp * cr;
    let m11 = cp * cr;
    let m21 = sy * sr + cy * sp * cr;

    let m02 = sy * cp;
    let m12 = -sp;
    let m22 = cy * cp;

    [
        [m00, m10, m20, 0.0],
        [m01, m11, m21, 0.0],
        [m02, m12, m22, 0.0],
        [pos[0], pos[1], pos[2], 1.0],
    ]
}

pub(crate) fn wrap_angle(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

fn mat4_identity() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

fn mat4_transform_point(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

/// Upper-left 3×3 cofactor matrix (proportional to inverse-transpose for normal transforms).
fn mat3_cofactor(m: &[[f32; 4]; 4]) -> [[f32; 3]; 3] {
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];
    [cross3(c1, c2), cross3(c2, c0), cross3(c0, c1)]
}

fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn compute_aabb(pts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in pts {
        for axis in 0..3 {
            min_p[axis] = min_p[axis].min(p[axis]);
            max_p[axis] = max_p[axis].max(p[axis]);
        }
    }
    (min_p, max_p)
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}
