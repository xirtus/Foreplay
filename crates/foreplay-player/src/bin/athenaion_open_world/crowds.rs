// SPDX-License-Identifier: MPL-2.0
//! Living pedestrian crowds strolling along Old Town streets, fountain plazas,
//! and the Harbor Promenade for the Athenaion Aegean Open World.

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use super::city_plan::CityLayout;
use super::types::{DynamicMeshDraw, MESH_ID_PEDESTRIAN, StreetKind};
use super::vehicles::{compose_trs_matrix, wrap_angle};
use super::world_gen::AegeanTerrain;

const MAX_DRAW_DIST_M: f32 = 260.0;
const ACTOR_RADIUS_M: f32 = 0.45;

#[derive(Debug, Clone, Copy)]
enum PedRoute {
    /// Strolls back and forth along a `ContourStreet` polyline in `layout.streets`.
    Street {
        street_idx: usize,
        seg_idx: usize,
        seg_t: f32,
        dir: f32,
        lateral_offset: f32,
    },
    /// Orbits around one of the 10 `FountainPlaza`s.
    PlazaOrbit {
        plaza_idx: usize,
        angle: f32,
        orbit_r: f32,
        angular_dir: f32,
    },
    /// Strolls along the Harbor Promenade (`z ≈ 328..336`, `x ∈ [-310, 310]`).
    HarborPromenade {
        min_x: f32,
        max_x: f32,
        z_lane: f32,
        dir: f32,
    },
}

#[derive(Debug, Clone)]
struct Pedestrian {
    pos: [f32; 3],
    yaw: f32,
    speed: f32,
    walk_phase: f32,
    tint: [f32; 4],
    route: PedRoute,
}

/// Manages 60–80+ living pedestrians strolling through Athenaion.
#[derive(Debug, Clone)]
pub struct PedestrianCrowd {
    peds: Vec<Pedestrian>,
}

impl PedestrianCrowd {
    /// Spawns `count` pedestrians distributed across `ContourStreet`s, `FountainPlaza`s,
    /// and the Harbor Promenade.
    pub fn spawn(terrain: &AegeanTerrain, layout: &CityLayout, count: usize) -> Self {
        let mut peds = Vec::with_capacity(count);
        let contour_indices: Vec<usize> = layout
            .streets
            .iter()
            .enumerate()
            .filter(|(_, s)| s.kind == StreetKind::ContourStreet && s.points.len() >= 3)
            .map(|(i, _)| i)
            .collect();

        let palette: &[[f32; 4]] = &[
            [0.92, 0.88, 0.80, 1.0], // linen cream
            [0.20, 0.44, 0.72, 1.0], // Aegean cobalt
            [0.80, 0.32, 0.22, 1.0], // terracotta red
            [0.86, 0.68, 0.24, 1.0], // saffron ochre
            [0.26, 0.50, 0.34, 1.0], // olive-laurel green
            [0.58, 0.28, 0.46, 1.0], // Tyrian plum
            [0.95, 0.94, 0.90, 1.0], // Cycladic white
        ];

        struct Rng(u32);
        impl Rng {
            fn next_u32(&mut self) -> u32 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 17;
                self.0 ^= self.0 << 5;
                self.0
            }
            fn next_f32(&mut self) -> f32 {
                (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_215.0
            }
        }
        let mut rng = Rng(0xA74E_C0DE_u32);

        for i in 0..count {
            let tint = palette[(rng.next_u32() as usize) % palette.len()];
            let speed = 1.15 + rng.next_f32() * 0.55;
            let walk_phase = rng.next_f32() * TAU;
            let bucket = i % 10;

            if bucket < 5 && !contour_indices.is_empty() {
                // 50% along ContourStreets
                let street_idx = contour_indices[(rng.next_u32() as usize) % contour_indices.len()];
                let pts = &layout.streets[street_idx].points;
                let seg_idx = (rng.next_u32() as usize) % (pts.len() - 1);
                let seg_t = rng.next_f32();
                let dir = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                let lateral_offset = (rng.next_f32() - 0.5) * 1.4;
                let (px, pz, yaw) = sample_street_point(pts, seg_idx, seg_t, lateral_offset, dir);
                let py = terrain.height_at(px, pz);
                peds.push(Pedestrian {
                    pos: [px, py, pz],
                    yaw,
                    speed,
                    walk_phase,
                    tint,
                    route: PedRoute::Street {
                        street_idx,
                        seg_idx,
                        seg_t,
                        dir,
                        lateral_offset,
                    },
                });
            } else if bucket < 8 && !layout.fountains.is_empty() {
                // 30% orbiting FountainPlazas
                let plaza_idx = (rng.next_u32() as usize) % layout.fountains.len();
                let plaza = &layout.fountains[plaza_idx];
                let angle = rng.next_f32() * TAU;
                let min_r = (plaza.radius * 0.36).max(3.8);
                let max_r = (plaza.radius * 0.82).max(min_r + 1.5);
                let orbit_r = min_r + rng.next_f32() * (max_r - min_r);
                let angular_dir = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                let px = plaza.x + angle.cos() * orbit_r;
                let pz = plaza.z + angle.sin() * orbit_r;
                let py = terrain.height_at(px, pz).max(plaza.y);
                let yaw = (-angle.sin() * angular_dir).atan2(angle.cos() * angular_dir);
                peds.push(Pedestrian {
                    pos: [px, py, pz],
                    yaw,
                    speed,
                    walk_phase,
                    tint,
                    route: PedRoute::PlazaOrbit {
                        plaza_idx,
                        angle,
                        orbit_r,
                        angular_dir,
                    },
                });
            } else {
                // 20% strolling along Harbor Promenade
                let min_x = -305.0;
                let max_x = 305.0;
                let px = min_x + rng.next_f32() * (max_x - min_x);
                let z_lane = 327.0 + rng.next_f32() * 9.0;
                let dir = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                let py = terrain.height_at(px, z_lane).max(2.6);
                let yaw = if dir > 0.0 {
                    std::f32::consts::FRAC_PI_2
                } else {
                    -std::f32::consts::FRAC_PI_2
                };
                peds.push(Pedestrian {
                    pos: [px, py, z_lane],
                    yaw,
                    speed,
                    walk_phase,
                    tint,
                    route: PedRoute::HarborPromenade {
                        min_x,
                        max_x,
                        z_lane,
                        dir,
                    },
                });
            }
        }

        Self { peds }
    }

    /// Advances all pedestrians by `dt` seconds, following routes and avoiding buildings.
    pub fn step(&mut self, dt: f32, terrain: &AegeanTerrain, layout: &CityLayout) {
        let dt = dt.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }

        for ped in &mut self.peds {
            let step_dist = ped.speed * dt;
            let (target_x, target_z, desired_yaw) = match &mut ped.route {
                PedRoute::Street {
                    street_idx,
                    seg_idx,
                    seg_t,
                    dir,
                    lateral_offset,
                } => {
                    let pts = &layout.streets[*street_idx].points;
                    let last_seg = pts.len().saturating_sub(2);
                    *seg_idx = (*seg_idx).min(last_seg);
                    let a = pts[*seg_idx];
                    let b = pts[*seg_idx + 1];
                    let seg_len = ((b[0] - a[0]).powi(2) + (b[2] - a[2]).powi(2))
                        .sqrt()
                        .max(0.5);
                    *seg_t += *dir * (step_dist / seg_len);
                    if *seg_t >= 1.0 {
                        if *seg_idx < last_seg {
                            *seg_idx += 1;
                            *seg_t -= 1.0;
                        } else {
                            *seg_t = 1.0;
                            *dir = -1.0;
                        }
                    } else if *seg_t <= 0.0 {
                        if *seg_idx > 0 {
                            *seg_idx -= 1;
                            *seg_t += 1.0;
                        } else {
                            *seg_t = 0.0;
                            *dir = 1.0;
                        }
                    }
                    sample_street_point(pts, *seg_idx, *seg_t, *lateral_offset, *dir)
                }
                PedRoute::PlazaOrbit {
                    plaza_idx,
                    angle,
                    orbit_r,
                    angular_dir,
                } => {
                    let plaza = &layout.fountains[*plaza_idx];
                    let d_ang = *angular_dir * (step_dist / orbit_r.max(1.5));
                    *angle = (*angle + d_ang).rem_euclid(TAU);
                    let tx = plaza.x + angle.cos() * *orbit_r;
                    let tz = plaza.z + angle.sin() * *orbit_r;
                    let tyaw = (-angle.sin() * *angular_dir).atan2(angle.cos() * *angular_dir);
                    (tx, tz, tyaw)
                }
                PedRoute::HarborPromenade {
                    min_x,
                    max_x,
                    z_lane,
                    dir,
                } => {
                    let mut nx = ped.pos[0] + *dir * step_dist;
                    if nx >= *max_x {
                        nx = *max_x;
                        *dir = -1.0;
                    } else if nx <= *min_x {
                        nx = *min_x;
                        *dir = 1.0;
                    }
                    let tyaw = if *dir > 0.0 {
                        std::f32::consts::FRAC_PI_2
                    } else {
                        -std::f32::consts::FRAC_PI_2
                    };
                    (nx, *z_lane, tyaw)
                }
            };

            // Smoothly avoid building footprints via `layout.is_blocked_for_actor`.
            if !layout.is_blocked_for_actor(target_x, target_z, ACTOR_RADIUS_M) {
                ped.pos[0] = target_x;
                ped.pos[2] = target_z;
                ped.pos[1] = terrain.height_at(target_x, target_z);
                let diff = wrap_angle(desired_yaw - ped.yaw);
                ped.yaw = wrap_angle(ped.yaw + diff * (dt * 8.0).min(1.0));
            } else {
                // Reverse direction on blockage so pedestrians never clip into walls.
                match &mut ped.route {
                    PedRoute::Street { dir, .. } => *dir = -*dir,
                    PedRoute::PlazaOrbit { angular_dir, .. } => *angular_dir = -*angular_dir,
                    PedRoute::HarborPromenade { dir, .. } => *dir = -*dir,
                }
                ped.yaw = wrap_angle(ped.yaw + std::f32::consts::PI);
            }

            ped.walk_phase = (ped.walk_phase + ped.speed * dt * 2.2) % TAU;
        }
    }

    /// Emits `DynamicMeshDraw` instances for all pedestrians within `260 m` of `camera_pos`.
    pub fn collect_draws(&self, camera_pos: [f32; 3]) -> Vec<DynamicMeshDraw> {
        let max_dist_sq = MAX_DRAW_DIST_M * MAX_DRAW_DIST_M;
        let mut draws = Vec::with_capacity(self.peds.len());

        for ped in &self.peds {
            let dx = ped.pos[0] - camera_pos[0];
            let dz = ped.pos[2] - camera_pos[2];
            if dx * dx + dz * dz > max_dist_sq {
                continue;
            }

            let bob_y = (ped.walk_phase * 2.0).sin().abs() * 0.045;
            let sway_roll = ped.walk_phase.sin() * 0.045;
            let lean_pitch = 0.04;
            let pos = [ped.pos[0], ped.pos[1] + bob_y, ped.pos[2]];

            draws.push(DynamicMeshDraw {
                mesh_id: MESH_ID_PEDESTRIAN,
                model_mat: compose_trs_matrix(pos, ped.yaw, lean_pitch, sway_roll),
                tint: ped.tint,
            });
        }

        draws
    }
}

fn sample_street_point(
    pts: &[[f32; 3]],
    seg_idx: usize,
    seg_t: f32,
    lateral_offset: f32,
    dir: f32,
) -> (f32, f32, f32) {
    let a = pts[seg_idx];
    let b = pts[seg_idx + 1];
    let dx = b[0] - a[0];
    let dz = b[2] - a[2];
    let len = (dx * dx + dz * dz).sqrt().max(0.001);
    let tx = dx / len;
    let tz = dz / len;
    let rx = -tz;
    let rz = tx;
    let px = a[0] + dx * seg_t + rx * lateral_offset;
    let pz = a[2] + dz * seg_t + rz * lateral_offset;
    let yaw = (tx * dir).atan2(tz * dir);
    (px, pz, yaw)
}
