// SPDX-License-Identifier: MPL-2.0
//! Destructible 1950s Classical Greek street props, Chaos-style strain-bond fracture
//! & ballistic debris solver, and pedestrian/rival horn-scatter & ragdoll knockback
//! for the Athenaion Aegean Open World.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::{PI, TAU};

use super::city_plan::CityLayout;
use super::types::{
    Biome, DynamicMeshDraw, MAT_CAR_GLASS, MAT_CAR_METAL, MAT_FOLIAGE_OLIVE, MAT_LIMESTONE,
    MAT_MARBLE, MAT_PLASTER, MAT_TERRACOTTA, MAT_WOOD, StreetKind, WorldVertex,
};
use super::world_gen::AegeanTerrain;

// ---------------------------------------------------------------------------
// Mesh IDs & Constants
// ---------------------------------------------------------------------------

/// Base dynamic mesh IDs for reactive props & debris shards (distinct from vehicle/tree IDs 0..=10).
pub const MESH_ID_PROP_AMPHORA: u32 = 100;
pub const MESH_ID_PROP_TAVERNA_TABLE: u32 = 101;
pub const MESH_ID_PROP_TAVERNA_CHAIR: u32 = 102;
pub const MESH_ID_PROP_OLIVE_CRATE: u32 = 103;
pub const MESH_ID_PROP_MARKET_AWNING: u32 = 104;
pub const MESH_ID_PROP_STREET_LAMP: u32 = 105;
pub const MESH_ID_PROP_STONE_BOLLARD: u32 = 106;
pub const MESH_ID_PROP_MARBLE_BALUSTRADE: u32 = 107;
pub const MESH_ID_PROP_DEBRIS_SHARD: u32 = 108;

const MAX_PROP_DRAW_DIST_M: f32 = 240.0;
const GRAVITY_MPS2: f32 = 9.81;
const MIN_NUDGE_STRAIN: f32 = 35.0;
const DEFAULT_SHARD_LIFETIME_SEC: f32 = 14.0;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Math Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PropRng {
    state: u64,
}

impl PropRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = len3(v);
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

/// Composes a column-major TRS 4x4 matrix (Y-yaw, X-pitch, Z-roll, uniform or non-uniform scale).
fn compose_trs(pos: [f32; 3], yaw: f32, pitch: f32, roll: f32, scale: [f32; 3]) -> [[f32; 4]; 4] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();

    // R = Ry(yaw) * Rx(pitch) * Rz(roll)
    let m00 = cy * cr + sy * sp * sr;
    let m01 = -cy * sr + sy * sp * cr;
    let m02 = sy * cp;

    let m10 = cp * sr;
    let m11 = cp * cr;
    let m12 = -sp;

    let m20 = -sy * cr + cy * sp * sr;
    let m21 = sy * sr + cy * sp * cr;
    let m22 = cy * cp;

    [
        [m00 * scale[0], m10 * scale[0], m20 * scale[0], 0.0],
        [m01 * scale[1], m11 * scale[1], m21 * scale[1], 0.0],
        [m02 * scale[2], m12 * scale[2], m22 * scale[2], 0.0],
        [pos[0], pos[1], pos[2], 1.0],
    ]
}

// ---------------------------------------------------------------------------
// Prop Archetypes & Material Physics Specs
// ---------------------------------------------------------------------------

/// 1950s Classical Greek street prop archetypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReactivePropKind {
    TerracottaAmphora,
    TavernaTable,
    TavernaChair,
    OliveCrate,
    MarketAwning,
    /// Wrought-iron street lamp matching `farol.glb` proportions.
    WroughtStreetLamp,
    StoneBollard,
    MarbleBalustrade,
}

impl ReactivePropKind {
    pub const ALL: [ReactivePropKind; 8] = [
        ReactivePropKind::TerracottaAmphora,
        ReactivePropKind::TavernaTable,
        ReactivePropKind::TavernaChair,
        ReactivePropKind::OliveCrate,
        ReactivePropKind::MarketAwning,
        ReactivePropKind::WroughtStreetLamp,
        ReactivePropKind::StoneBollard,
        ReactivePropKind::MarbleBalustrade,
    ];

    #[inline]
    pub fn mesh_id(self) -> u32 {
        match self {
            ReactivePropKind::TerracottaAmphora => MESH_ID_PROP_AMPHORA,
            ReactivePropKind::TavernaTable => MESH_ID_PROP_TAVERNA_TABLE,
            ReactivePropKind::TavernaChair => MESH_ID_PROP_TAVERNA_CHAIR,
            ReactivePropKind::OliveCrate => MESH_ID_PROP_OLIVE_CRATE,
            ReactivePropKind::MarketAwning => MESH_ID_PROP_MARKET_AWNING,
            ReactivePropKind::WroughtStreetLamp => MESH_ID_PROP_STREET_LAMP,
            ReactivePropKind::StoneBollard => MESH_ID_PROP_STONE_BOLLARD,
            ReactivePropKind::MarbleBalustrade => MESH_ID_PROP_MARBLE_BALUSTRADE,
        }
    }

    #[inline]
    pub fn spec(self) -> PropMaterialSpec {
        match self {
            ReactivePropKind::TerracottaAmphora => PropMaterialSpec {
                mass_kg: 18.0,
                fracture_strain_threshold: 110.0,
                restitution: 0.32,
                friction: 0.65,
                shard_count: 7,
                shard_mat_id: MAT_TERRACOTTA,
                shard_color: [0.76, 0.36, 0.22],
                collision_radius: 0.38,
                height: 0.95,
            },
            ReactivePropKind::TavernaTable => PropMaterialSpec {
                mass_kg: 34.0,
                fracture_strain_threshold: 380.0,
                restitution: 0.25,
                friction: 0.72,
                shard_count: 6,
                shard_mat_id: MAT_WOOD,
                shard_color: [0.46, 0.30, 0.18],
                collision_radius: 0.68,
                height: 0.78,
            },
            ReactivePropKind::TavernaChair => PropMaterialSpec {
                mass_kg: 9.0,
                fracture_strain_threshold: 210.0,
                restitution: 0.35,
                friction: 0.60,
                shard_count: 5,
                shard_mat_id: MAT_WOOD,
                shard_color: [0.22, 0.46, 0.68],
                collision_radius: 0.36,
                height: 0.85,
            },
            ReactivePropKind::OliveCrate => PropMaterialSpec {
                mass_kg: 22.0,
                fracture_strain_threshold: 240.0,
                restitution: 0.28,
                friction: 0.68,
                shard_count: 6,
                shard_mat_id: MAT_WOOD,
                shard_color: [0.58, 0.42, 0.24],
                collision_radius: 0.48,
                height: 0.62,
            },
            ReactivePropKind::MarketAwning => PropMaterialSpec {
                mass_kg: 28.0,
                fracture_strain_threshold: 290.0,
                restitution: 0.20,
                friction: 0.75,
                shard_count: 5,
                shard_mat_id: MAT_PLASTER,
                shard_color: [0.88, 0.82, 0.68],
                collision_radius: 1.05,
                height: 2.35,
            },
            ReactivePropKind::WroughtStreetLamp => PropMaterialSpec {
                mass_kg: 85.0,
                fracture_strain_threshold: 620.0,
                restitution: 0.22,
                friction: 0.58,
                shard_count: 5,
                shard_mat_id: MAT_CAR_METAL,
                shard_color: [0.14, 0.16, 0.18],
                collision_radius: 0.30,
                height: 3.60,
            },
            ReactivePropKind::StoneBollard => PropMaterialSpec {
                mass_kg: 160.0,
                fracture_strain_threshold: 1150.0,
                restitution: 0.18,
                friction: 0.82,
                shard_count: 4,
                shard_mat_id: MAT_LIMESTONE,
                shard_color: [0.78, 0.74, 0.66],
                collision_radius: 0.32,
                height: 0.92,
            },
            ReactivePropKind::MarbleBalustrade => PropMaterialSpec {
                mass_kg: 130.0,
                fracture_strain_threshold: 860.0,
                restitution: 0.22,
                friction: 0.78,
                shard_count: 6,
                shard_mat_id: MAT_MARBLE,
                shard_color: [0.92, 0.90, 0.86],
                collision_radius: 0.85,
                height: 1.02,
            },
        }
    }
}

/// Physical and fracture properties of a prop archetype.
#[derive(Debug, Clone, Copy)]
pub struct PropMaterialSpec {
    pub mass_kg: f32,
    pub fracture_strain_threshold: f32,
    pub restitution: f32,
    pub friction: f32,
    pub shard_count: usize,
    pub shard_mat_id: u32,
    pub shard_color: [f32; 3],
    pub collision_radius: f32,
    pub height: f32,
}

// ---------------------------------------------------------------------------
// Prop Instance & Debris Shard State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropState {
    Intact,
    Toppled,
    Shattered,
}

#[derive(Debug, Clone)]
pub struct ReactiveProp {
    pub id: u32,
    pub kind: ReactivePropKind,
    pub pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub scale: f32,
    pub tint: [f32; 4],
    pub state: PropState,
    pub vel: [f32; 3],
    pub angular_vel: [f32; 3],
    pub accumulated_strain: f32,
}

/// Ballistic debris shard emitted when a prop fractures.
#[derive(Debug, Clone)]
pub struct PropDebrisShard {
    pub id: u32,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub angular_vel: [f32; 3],
    pub scale: [f32; 3],
    pub restitution: f32,
    pub friction: f32,
    pub radius: f32,
    pub tint: [f32; 4],
    pub age_sec: f32,
    pub max_age_sec: f32,
    pub settled: bool,
}

/// Summary returned by `ChaosPropSolver` impact methods.
#[derive(Debug, Clone, Copy, Default)]
pub struct PropImpactReport {
    pub props_toppled: usize,
    pub props_shattered: usize,
    pub shards_spawned: usize,
}

// ---------------------------------------------------------------------------
// ReactivePropWorld
// ---------------------------------------------------------------------------

/// Manages all interactive, destructible street props and active debris shards.
#[derive(Debug, Clone)]
pub struct ReactivePropWorld {
    pub props: Vec<ReactiveProp>,
    pub shards: Vec<PropDebrisShard>,
    next_shard_id: u32,
    rng: PropRng,
}

impl ReactivePropWorld {
    /// Creates an empty prop world (useful for targeted unit tests).
    pub fn empty(seed: u64) -> Self {
        Self {
            props: Vec::new(),
            shards: Vec::new(),
            next_shard_id: 1,
            rng: PropRng::new(seed),
        }
    }

    /// Inserts a single prop at `pos` (snapped to `y = pos[1]`) and returns its index.
    pub fn push_prop(
        &mut self,
        kind: ReactivePropKind,
        pos: [f32; 3],
        yaw: f32,
        scale: f32,
    ) -> usize {
        let id = self.props.len() as u32 + 1;
        let spec = kind.spec();
        let tint = [
            spec.shard_color[0],
            spec.shard_color[1],
            spec.shard_color[2],
            1.0,
        ];
        let idx = self.props.len();
        self.props.push(ReactiveProp {
            id,
            kind,
            pos,
            yaw,
            pitch: 0.0,
            roll: 0.0,
            scale,
            tint,
            state: PropState::Intact,
            vel: [0.0; 3],
            angular_vel: [0.0; 3],
            accumulated_strain: 0.0,
        });
        idx
    }

    /// Spawns 500+ interactive 1950s Greek street props along streets, fountain plazas,
    /// the harbor promenade, and acropolis approaches.
    pub fn spawn(terrain: &AegeanTerrain, layout: &CityLayout, seed: u64) -> Self {
        let mut world = Self::empty(seed ^ 0x51A7_E042);

        // 1. Fountain plazas: ring of amphorae, taverna tables/chairs, stone bollards, lamps.
        for plaza in &layout.fountains {
            let lamp_count = 6usize;
            for i in 0..lamp_count {
                let ang = (i as f32 / lamp_count as f32) * TAU + 0.25;
                let r = plaza.radius + 1.4;
                let x = plaza.x + ang.cos() * r;
                let z = plaza.z + ang.sin() * r;
                let y = terrain.height_at(x, z);
                world.push_prop(ReactivePropKind::WroughtStreetLamp, [x, y, z], -ang, 1.0);
            }

            let ring_count = 14usize;
            for i in 0..ring_count {
                let ang = (i as f32 / ring_count as f32) * TAU;
                let r = plaza.radius + world.rng.range_f32(2.6, 5.8);
                let x = plaza.x + ang.cos() * r;
                let z = plaza.z + ang.sin() * r;
                let y = terrain.height_at(x, z);
                let kind = match i % 5 {
                    0 => ReactivePropKind::TerracottaAmphora,
                    1 => ReactivePropKind::TavernaTable,
                    2 => ReactivePropKind::TavernaChair,
                    3 => ReactivePropKind::OliveCrate,
                    _ => ReactivePropKind::StoneBollard,
                };
                let scale = world.rng.range_f32(0.92, 1.10);
                world.push_prop(kind, [x, y, z], ang + PI * 0.5, scale);
                if kind == ReactivePropKind::TavernaTable {
                    // Pair a chair beside the taverna table.
                    let cx = x + (ang + 0.35).cos() * 0.95;
                    let cz = z + (ang + 0.35).sin() * 0.95;
                    let cy = terrain.height_at(cx, cz);
                    world.push_prop(ReactivePropKind::TavernaChair, [cx, cy, cz], ang + PI, 1.0);
                }
            }
        }

        // 2. Harbor Promenade (z ≈ 325..345, x ∈ [-310, 310]): bollards, balustrades, lamps, awnings, crates.
        let mut hx = -300.0f32;
        let mut h_idx = 0usize;
        while hx <= 300.0 {
            let z_edge = 338.0;
            let y_edge = terrain.height_at(hx, z_edge);
            if h_idx % 2 == 0 {
                world.push_prop(
                    ReactivePropKind::MarbleBalustrade,
                    [hx, y_edge, z_edge],
                    0.0,
                    1.0,
                );
            } else {
                world.push_prop(
                    ReactivePropKind::StoneBollard,
                    [hx, y_edge, z_edge],
                    0.0,
                    1.0,
                );
            }
            if h_idx % 3 == 0 {
                let z_lamp = 330.0;
                let y_lamp = terrain.height_at(hx, z_lamp);
                world.push_prop(
                    ReactivePropKind::WroughtStreetLamp,
                    [hx, y_lamp, z_lamp],
                    PI,
                    1.0,
                );
            }
            if h_idx % 4 == 1 {
                let z_stall = 324.5;
                let y_stall = terrain.height_at(hx, z_stall);
                world.push_prop(
                    ReactivePropKind::MarketAwning,
                    [hx, y_stall, z_stall],
                    0.0,
                    1.0,
                );
                world.push_prop(
                    ReactivePropKind::OliveCrate,
                    [
                        hx + 0.9,
                        terrain.height_at(hx + 0.9, z_stall + 0.7),
                        z_stall + 0.7,
                    ],
                    0.3,
                    1.0,
                );
            }
            hx += 11.0;
            h_idx += 1;
        }

        // 3. Old Town ContourStreets & SteppedAlleys: amphorae, crates, taverna sets, lamps, awnings.
        for (s_idx, street) in layout.streets.iter().enumerate() {
            if street.kind != StreetKind::ContourStreet && street.kind != StreetKind::SteppedAlley {
                continue;
            }
            if street.points.len() < 2 {
                continue;
            }
            let step = if street.kind == StreetKind::ContourStreet {
                2
            } else {
                3
            };
            for p_idx in (0..street.points.len() - 1).step_by(step) {
                let p0 = street.points[p_idx];
                let p1 = street.points[p_idx + 1];
                let dx = p1[0] - p0[0];
                let dz = p1[2] - p0[2];
                let seg_len = (dx * dx + dz * dz).sqrt();
                if seg_len < 1.0 {
                    continue;
                }
                let dir_x = dx / seg_len;
                let dir_z = dz / seg_len;
                let perp_x = -dir_z;
                let perp_z = dir_x;
                let side = if (s_idx + p_idx) % 2 == 0 { 1.0 } else { -1.0 };
                let offset = (street.half_width + 0.85).max(2.2) * side;
                let px = p0[0] + perp_x * offset;
                let pz = p0[2] + perp_z * offset;
                let py = terrain.height_at(px, pz);
                if py < 1.0 {
                    continue;
                }
                let yaw = dir_x.atan2(dir_z);
                let kind = match (s_idx + p_idx) % 7 {
                    0 | 1 => ReactivePropKind::TerracottaAmphora,
                    2 => ReactivePropKind::OliveCrate,
                    3 => ReactivePropKind::TavernaTable,
                    4 => ReactivePropKind::TavernaChair,
                    5 => ReactivePropKind::WroughtStreetLamp,
                    _ => ReactivePropKind::MarketAwning,
                };
                let scale = world.rng.range_f32(0.94, 1.08);
                world.push_prop(kind, [px, py, pz], yaw, scale);
                if world.props.len() >= 900 {
                    break;
                }
            }
            if world.props.len() >= 900 {
                break;
            }
        }

        // 4. Acropolis Approaches (encircling 330, -140): marble balustrades, amphorae, stone bollards.
        let acrop_center = [330.0f32, -140.0f32];
        for i in 0..48usize {
            let ang = (i as f32 / 48.0) * TAU;
            let r = 56.0 + (i % 3) as f32 * 14.0;
            let x = acrop_center[0] + ang.cos() * r;
            let z = acrop_center[1] + ang.sin() * r;
            let y = terrain.height_at(x, z);
            if terrain.biome_at(x, z) == Biome::AcropolisMassif || y > 18.0 {
                let kind = match i % 3 {
                    0 => ReactivePropKind::MarbleBalustrade,
                    1 => ReactivePropKind::TerracottaAmphora,
                    _ => ReactivePropKind::StoneBollard,
                };
                world.push_prop(kind, [x, y, z], ang + PI * 0.5, 1.0);
            }
        }

        world
    }

    pub fn intact_count(&self) -> usize {
        self.props
            .iter()
            .filter(|p| p.state == PropState::Intact)
            .count()
    }

    pub fn shattered_count(&self) -> usize {
        self.props
            .iter()
            .filter(|p| p.state == PropState::Shattered)
            .count()
    }

    /// Emits `DynamicMeshDraw` instances for intact/toppled props and active debris shards
    /// within `MAX_PROP_DRAW_DIST_M` of `camera_pos`.
    pub fn emit_draws(&self, camera_pos: [f32; 3], out: &mut Vec<DynamicMeshDraw>) {
        let max_d2 = MAX_PROP_DRAW_DIST_M * MAX_PROP_DRAW_DIST_M;

        for prop in &self.props {
            if prop.state == PropState::Shattered {
                continue;
            }
            let dx = prop.pos[0] - camera_pos[0];
            let dz = prop.pos[2] - camera_pos[2];
            if dx * dx + dz * dz > max_d2 {
                continue;
            }
            let model_mat = compose_trs(
                prop.pos,
                prop.yaw,
                prop.pitch,
                prop.roll,
                [prop.scale, prop.scale, prop.scale],
            );
            out.push(DynamicMeshDraw {
                mesh_id: prop.kind.mesh_id(),
                model_mat,
                tint: prop.tint,
            });
        }

        for shard in &self.shards {
            let dx = shard.pos[0] - camera_pos[0];
            let dz = shard.pos[2] - camera_pos[2];
            if dx * dx + dz * dz > max_d2 {
                continue;
            }
            let model_mat = compose_trs(shard.pos, shard.yaw, shard.pitch, shard.roll, shard.scale);
            out.push(DynamicMeshDraw {
                mesh_id: MESH_ID_PROP_DEBRIS_SHARD,
                model_mat,
                tint: shard.tint,
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Procedural WorldVertex Mesh Builders
// ---------------------------------------------------------------------------

/// Prebuilt procedural meshes for all 8 `ReactivePropKind` archetypes + debris shard.
#[derive(Debug, Clone)]
pub struct PropMeshBank {
    pub meshes: [(u32, Vec<WorldVertex>, Vec<u32>); 9],
}

impl PropMeshBank {
    pub fn build() -> Self {
        let mut idx = 0;
        let mut entries: [(u32, Vec<WorldVertex>, Vec<u32>); 9] = std::array::from_fn(|_| {
            let res = if idx < 8 {
                let kind = ReactivePropKind::ALL[idx];
                let (v, i) = build_prop_mesh(kind);
                (kind.mesh_id(), v, i)
            } else {
                let (v, i) = build_debris_shard_mesh();
                (MESH_ID_PROP_DEBRIS_SHARD, v, i)
            };
            idx += 1;
            res
        });
        // Ensure deterministic order
        let _ = &mut entries;
        Self { meshes: entries }
    }

    pub fn get(&self, mesh_id: u32) -> Option<&(u32, Vec<WorldVertex>, Vec<u32>)> {
        self.meshes.iter().find(|(id, _, _)| *id == mesh_id)
    }
}

fn push_box(
    verts: &mut Vec<WorldVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    half: [f32; 3],
    rgb: [f32; 3],
    mat_id: u32,
    seed: f32,
) {
    let faces: [([f32; 3], [[f32; 3]; 4], f32); 6] = [
        // +Y top
        (
            [0.0, 1.0, 0.0],
            [
                [-half[0], half[1], half[2]],
                [half[0], half[1], half[2]],
                [half[0], half[1], -half[2]],
                [-half[0], half[1], -half[2]],
            ],
            1.0,
        ),
        // -Y bottom
        (
            [0.0, -1.0, 0.0],
            [
                [-half[0], -half[1], -half[2]],
                [half[0], -half[1], -half[2]],
                [half[0], -half[1], half[2]],
                [-half[0], -half[1], half[2]],
            ],
            0.55,
        ),
        // +X
        (
            [1.0, 0.0, 0.0],
            [
                [half[0], -half[1], half[2]],
                [half[0], -half[1], -half[2]],
                [half[0], half[1], -half[2]],
                [half[0], half[1], half[2]],
            ],
            0.85,
        ),
        // -X
        (
            [-1.0, 0.0, 0.0],
            [
                [-half[0], -half[1], -half[2]],
                [-half[0], -half[1], half[2]],
                [-half[0], half[1], half[2]],
                [-half[0], half[1], -half[2]],
            ],
            0.85,
        ),
        // +Z
        (
            [0.0, 0.0, 1.0],
            [
                [-half[0], -half[1], half[2]],
                [half[0], -half[1], half[2]],
                [half[0], half[1], half[2]],
                [-half[0], half[1], half[2]],
            ],
            0.90,
        ),
        // -Z
        (
            [0.0, 0.0, -1.0],
            [
                [half[0], -half[1], -half[2]],
                [-half[0], -half[1], -half[2]],
                [-half[0], half[1], -half[2]],
                [half[0], half[1], -half[2]],
            ],
            0.90,
        ),
    ];

    for (n, corners, ao) in faces {
        let base = verts.len() as u32;
        for c in corners {
            verts.push(WorldVertex::new(
                [center[0] + c[0], center[1] + c[1], center[2] + c[2]],
                n,
                rgb,
                mat_id,
                ao,
                seed,
            ));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn push_lathe(
    verts: &mut Vec<WorldVertex>,
    indices: &mut Vec<u32>,
    profile: &[(f32, f32)], // (radius, y)
    segments: usize,
    rgb: [f32; 3],
    mat_id: u32,
    seed: f32,
) {
    if profile.len() < 2 || segments < 3 {
        return;
    }
    let stride = segments + 1;
    let base = verts.len() as u32;

    for (r_idx, &(rad, y)) in profile.iter().enumerate() {
        let dy = if r_idx + 1 < profile.len() {
            profile[r_idx + 1].1 - y
        } else {
            y - profile[r_idx - 1].1
        };
        let dr = if r_idx + 1 < profile.len() {
            profile[r_idx + 1].0 - rad
        } else {
            rad - profile[r_idx - 1].0
        };
        let ao = 0.70 + 0.30 * (r_idx as f32 / (profile.len() - 1) as f32);
        for s in 0..=segments {
            let ang = (s as f32 / segments as f32) * TAU;
            let (sa, ca) = ang.sin_cos();
            let n = normalize3([ca * dy, -dr, sa * dy]);
            verts.push(WorldVertex::new(
                [ca * rad, y, sa * rad],
                n,
                rgb,
                mat_id,
                ao,
                seed,
            ));
        }
    }

    for r in 0..(profile.len() - 1) {
        for s in 0..segments {
            let i0 = base + (r * stride + s) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + stride as u32;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
}

/// Builds a procedural `WorldVertex` mesh for the requested `ReactivePropKind`.
pub fn build_prop_mesh(kind: ReactivePropKind) -> (Vec<WorldVertex>, Vec<u32>) {
    let mut v = Vec::new();
    let mut idx = Vec::new();

    match kind {
        ReactivePropKind::TerracottaAmphora => {
            let profile = [
                (0.08, 0.0),
                (0.14, 0.08),
                (0.30, 0.36),
                (0.32, 0.56),
                (0.15, 0.74),
                (0.12, 0.88),
                (0.17, 0.95),
            ];
            push_lathe(
                &mut v,
                &mut idx,
                &profile,
                12,
                [0.76, 0.36, 0.22],
                MAT_TERRACOTTA,
                1.1,
            );
            // Two side handles
            for side in [-1.0f32, 1.0] {
                push_box(
                    &mut v,
                    &mut idx,
                    [side * 0.22, 0.68, 0.0],
                    [0.04, 0.14, 0.03],
                    [0.72, 0.33, 0.20],
                    MAT_TERRACOTTA,
                    1.2,
                );
            }
        }
        ReactivePropKind::TavernaTable => {
            // Round/square bistro tabletop + 4 legs
            push_box(
                &mut v,
                &mut idx,
                [0.0, 0.74, 0.0],
                [0.52, 0.04, 0.52],
                [0.88, 0.86, 0.82],
                MAT_MARBLE,
                2.1,
            );
            for lx in [-0.40f32, 0.40] {
                for lz in [-0.40f32, 0.40] {
                    push_box(
                        &mut v,
                        &mut idx,
                        [lx, 0.36, lz],
                        [0.04, 0.36, 0.04],
                        [0.46, 0.30, 0.18],
                        MAT_WOOD,
                        2.2,
                    );
                }
            }
        }
        ReactivePropKind::TavernaChair => {
            // Aegean blue painted wooden chair: seat, 4 legs, backrest
            let blue = [0.22, 0.46, 0.68];
            push_box(
                &mut v,
                &mut idx,
                [0.0, 0.44, 0.0],
                [0.23, 0.03, 0.23],
                blue,
                MAT_WOOD,
                3.1,
            );
            for lx in [-0.19f32, 0.19] {
                for lz in [-0.19f32, 0.19] {
                    push_box(
                        &mut v,
                        &mut idx,
                        [lx, 0.22, lz],
                        [0.025, 0.22, 0.025],
                        blue,
                        MAT_WOOD,
                        3.2,
                    );
                }
            }
            push_box(
                &mut v,
                &mut idx,
                [0.0, 0.68, -0.20],
                [0.22, 0.21, 0.025],
                blue,
                MAT_WOOD,
                3.3,
            );
        }
        ReactivePropKind::OliveCrate => {
            // Wooden crate + olive pile on top
            push_box(
                &mut v,
                &mut idx,
                [0.0, 0.28, 0.0],
                [0.38, 0.28, 0.30],
                [0.58, 0.42, 0.24],
                MAT_WOOD,
                4.1,
            );
            push_box(
                &mut v,
                &mut idx,
                [0.0, 0.56, 0.0],
                [0.32, 0.06, 0.24],
                [0.32, 0.46, 0.20],
                MAT_FOLIAGE_OLIVE,
                4.2,
            );
        }
        ReactivePropKind::MarketAwning => {
            // Two timber uprights + sloped striped canvas canopy
            push_box(
                &mut v,
                &mut idx,
                [-0.95, 1.10, 0.0],
                [0.05, 1.10, 0.05],
                [0.48, 0.32, 0.18],
                MAT_WOOD,
                5.1,
            );
            push_box(
                &mut v,
                &mut idx,
                [0.95, 1.10, 0.0],
                [0.05, 1.10, 0.05],
                [0.48, 0.32, 0.18],
                MAT_WOOD,
                5.1,
            );
            push_box(
                &mut v,
                &mut idx,
                [0.0, 2.24, 0.18],
                [1.08, 0.05, 0.72],
                [0.88, 0.82, 0.68],
                MAT_PLASTER,
                5.2,
            );
        }
        ReactivePropKind::WroughtStreetLamp => {
            // Classic farol-style wrought-iron lamp post + glass lantern head
            let iron = [0.14, 0.16, 0.18];
            let post_profile = [
                (0.18, 0.0),
                (0.16, 0.25),
                (0.08, 0.55),
                (0.06, 2.95),
                (0.11, 3.05),
            ];
            push_lathe(
                &mut v,
                &mut idx,
                &post_profile,
                10,
                iron,
                MAT_CAR_METAL,
                6.1,
            );
            push_box(
                &mut v,
                &mut idx,
                [0.0, 3.32, 0.0],
                [0.18, 0.22, 0.18],
                [0.95, 0.88, 0.62],
                MAT_CAR_GLASS,
                6.2,
            );
            push_box(
                &mut v,
                &mut idx,
                [0.0, 3.58, 0.0],
                [0.22, 0.05, 0.22],
                iron,
                MAT_CAR_METAL,
                6.3,
            );
        }
        ReactivePropKind::StoneBollard => {
            let profile = [
                (0.24, 0.0),
                (0.22, 0.16),
                (0.19, 0.72),
                (0.22, 0.82),
                (0.14, 0.92),
            ];
            push_lathe(
                &mut v,
                &mut idx,
                &profile,
                10,
                [0.78, 0.74, 0.66],
                MAT_LIMESTONE,
                7.1,
            );
        }
        ReactivePropKind::MarbleBalustrade => {
            let marble = [0.92, 0.90, 0.86];
            // Base plinth + top rail + 3 balusters
            push_box(
                &mut v,
                &mut idx,
                [0.0, 0.10, 0.0],
                [0.82, 0.10, 0.16],
                marble,
                MAT_MARBLE,
                8.1,
            );
            push_box(
                &mut v,
                &mut idx,
                [0.0, 0.94, 0.0],
                [0.84, 0.08, 0.18],
                marble,
                MAT_MARBLE,
                8.2,
            );
            for bx in [-0.56f32, 0.0, 0.56] {
                push_box(
                    &mut v,
                    &mut idx,
                    [bx, 0.52, 0.0],
                    [0.09, 0.34, 0.09],
                    marble,
                    MAT_MARBLE,
                    8.3,
                );
            }
        }
    }

    (v, idx)
}

/// Builds a faceted irregular debris shard mesh (`MESH_ID_PROP_DEBRIS_SHARD`).
pub fn build_debris_shard_mesh() -> (Vec<WorldVertex>, Vec<u32>) {
    let mut v = Vec::new();
    let mut idx = Vec::new();
    let pts = [
        [0.0, 0.14, 0.0],
        [0.14, -0.04, 0.09],
        [-0.12, -0.06, 0.11],
        [0.02, -0.05, -0.14],
        [0.0, -0.12, 0.0],
    ];
    let tris = [
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 1],
        [4, 2, 1],
        [4, 3, 2],
        [4, 1, 3],
    ];
    for t in tris {
        let p0 = pts[t[0]];
        let p1 = pts[t[1]];
        let p2 = pts[t[2]];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = normalize3(cross3(e1, e2));
        let base = v.len() as u32;
        v.push(WorldVertex::new(
            p0,
            n,
            [1.0, 1.0, 1.0],
            MAT_TERRACOTTA,
            0.9,
            9.0,
        ));
        v.push(WorldVertex::new(
            p1,
            n,
            [1.0, 1.0, 1.0],
            MAT_TERRACOTTA,
            0.85,
            9.0,
        ));
        v.push(WorldVertex::new(
            p2,
            n,
            [1.0, 1.0, 1.0],
            MAT_TERRACOTTA,
            0.85,
            9.0,
        ));
        idx.extend_from_slice(&[base, base + 1, base + 2]);
    }
    (v, idx)
}

// ---------------------------------------------------------------------------
// ChaosPropSolver: Strain-Bond Fracture & Ballistic Debris Solver
// ---------------------------------------------------------------------------

pub struct ChaosPropSolver;

impl ChaosPropSolver {
    /// Evaluates a moving vehicle (`vehicle_pos`, `vehicle_vel`, `vehicle_radius`) against
    /// all nearby intact or toppled props, either toppling them or shattering them into shards.
    pub fn apply_vehicle_impact(
        world: &mut ReactivePropWorld,
        vehicle_pos: [f32; 3],
        vehicle_vel: [f32; 3],
        vehicle_radius: f32,
    ) -> PropImpactReport {
        let speed = len3(vehicle_vel);
        if speed < 0.25 {
            return PropImpactReport::default();
        }
        // Vehicle momentum proxy (approx 1,200 kg chassis scaled into strain units)
        let base_impulse = speed * 42.0;
        Self::apply_radial_impulse(
            world,
            vehicle_pos,
            vehicle_radius + 0.35,
            base_impulse,
            vehicle_vel,
        )
    }

    /// Evaluates a player melee strike or projectile hit at `hit_pos`.
    pub fn apply_melee_or_projectile_hit(
        world: &mut ReactivePropWorld,
        hit_pos: [f32; 3],
        impulse_dir: [f32; 3],
        force: f32,
        radius: f32,
    ) -> PropImpactReport {
        let dir = normalize3(impulse_dir);
        let bias_vel = [
            dir[0] * (force * 0.03),
            dir[1] * (force * 0.03),
            dir[2] * (force * 0.03),
        ];
        Self::apply_radial_impulse(world, hit_pos, radius, force, bias_vel)
    }

    /// Evaluates an omnidirectional shockwave at `origin` with `radius` and `peak_impulse`.
    pub fn apply_shockwave(
        world: &mut ReactivePropWorld,
        origin: [f32; 3],
        radius: f32,
        peak_impulse: f32,
    ) -> PropImpactReport {
        Self::apply_radial_impulse(world, origin, radius, peak_impulse, [0.0, 2.5, 0.0])
    }

    fn apply_radial_impulse(
        world: &mut ReactivePropWorld,
        origin: [f32; 3],
        radius: f32,
        peak_impulse: f32,
        inherited_vel: [f32; 3],
    ) -> PropImpactReport {
        let mut report = PropImpactReport::default();
        let mut to_shatter = Vec::new();

        for (idx, prop) in world.props.iter_mut().enumerate() {
            if prop.state == PropState::Shattered {
                continue;
            }
            let spec = prop.kind.spec();
            let hit_r = radius + spec.collision_radius * prop.scale;
            let dx = prop.pos[0] - origin[0];
            let dy = (prop.pos[1] + spec.height * 0.4) - origin[1];
            let dz = prop.pos[2] - origin[2];
            let dist2 = dx * dx + dy * dy + dz * dz;
            if dist2 > hit_r * hit_r {
                continue;
            }

            let dist = dist2.sqrt().max(0.05);
            let falloff = (1.0 - (dist / hit_r) * 0.55).clamp(0.25, 1.0);
            let strain = peak_impulse * falloff;
            if strain < MIN_NUDGE_STRAIN {
                continue;
            }

            prop.accumulated_strain += strain;
            let away = normalize3([dx, 0.35, dz]);

            if prop.accumulated_strain >= spec.fracture_strain_threshold {
                prop.state = PropState::Shattered;
                report.props_shattered += 1;
                to_shatter.push((idx, away, strain));
            } else {
                if prop.state == PropState::Intact {
                    prop.state = PropState::Toppled;
                    report.props_toppled += 1;
                }
                let kick = (strain / spec.mass_kg.max(1.0)).clamp(1.2, 12.0);
                prop.vel[0] += away[0] * kick + inherited_vel[0] * 0.35;
                prop.vel[1] += (1.5 + kick * 0.35).min(6.0);
                prop.vel[2] += away[2] * kick + inherited_vel[2] * 0.35;
                prop.angular_vel[0] += away[2] * 4.5;
                prop.angular_vel[2] -= away[0] * 4.5;
            }
        }

        for (idx, away, strain) in to_shatter {
            let spawned = Self::spawn_shards_for_prop(world, idx, away, inherited_vel, strain);
            report.shards_spawned += spawned;
        }

        report
    }

    fn spawn_shards_for_prop(
        world: &mut ReactivePropWorld,
        prop_idx: usize,
        away: [f32; 3],
        inherited_vel: [f32; 3],
        strain: f32,
    ) -> usize {
        let prop = &world.props[prop_idx];
        let spec = prop.kind.spec();
        let origin = [prop.pos[0], prop.pos[1] + spec.height * 0.45, prop.pos[2]];
        let tint = prop.tint;
        let base_speed = (strain / spec.mass_kg.max(1.0)).clamp(2.5, 14.0);

        for i in 0..spec.shard_count {
            let ang = (i as f32 / spec.shard_count as f32) * TAU + world.rng.range_f32(-0.35, 0.35);
            let radial = world.rng.range_f32(0.55, 1.25) * base_speed;
            let loft = world.rng.range_f32(2.2, 6.2);
            let vx = ang.cos() * radial + away[0] * base_speed * 0.6 + inherited_vel[0] * 0.35;
            let vz = ang.sin() * radial + away[2] * base_speed * 0.6 + inherited_vel[2] * 0.35;
            let vy = loft + inherited_vel[1].max(0.0) * 0.25;

            let sx = world.rng.range_f32(0.75, 1.45);
            let sy = world.rng.range_f32(0.65, 1.30);
            let sz = world.rng.range_f32(0.75, 1.45);
            let id = world.next_shard_id;
            world.next_shard_id = world.next_shard_id.wrapping_add(1);

            world.shards.push(PropDebrisShard {
                id,
                pos: [
                    origin[0] + ang.cos() * 0.14,
                    origin[1] + world.rng.range_f32(-0.15, 0.22),
                    origin[2] + ang.sin() * 0.14,
                ],
                vel: [vx, vy, vz],
                yaw: world.rng.range_f32(0.0, TAU),
                pitch: world.rng.range_f32(0.0, TAU),
                roll: world.rng.range_f32(0.0, TAU),
                angular_vel: [
                    world.rng.range_f32(-9.0, 9.0),
                    world.rng.range_f32(-9.0, 9.0),
                    world.rng.range_f32(-9.0, 9.0),
                ],
                scale: [sx, sy, sz],
                restitution: spec.restitution,
                friction: spec.friction,
                radius: 0.12 * sy,
                tint,
                age_sec: 0.0,
                max_age_sec: DEFAULT_SHARD_LIFETIME_SEC,
                settled: false,
            });
        }

        spec.shard_count
    }

    /// Integrates toppled props and ballistic debris shards against gravity and `terrain.height_at`.
    pub fn step(world: &mut ReactivePropWorld, terrain: &AegeanTerrain, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        // Step toppled rigid props.
        for prop in &mut world.props {
            if prop.state != PropState::Toppled {
                continue;
            }
            let spec = prop.kind.spec();
            let moving = len3(prop.vel) > 0.04 || len3(prop.angular_vel) > 0.04;
            if !moving && prop.pitch.abs() > 1.2 {
                continue;
            }

            prop.vel[1] -= GRAVITY_MPS2 * dt;
            prop.pos[0] += prop.vel[0] * dt;
            prop.pos[1] += prop.vel[1] * dt;
            prop.pos[2] += prop.vel[2] * dt;

            // Tilt toward horizontal (pi/2) when toppled
            prop.pitch = (prop.pitch + prop.angular_vel[0] * dt).clamp(-PI * 0.52, PI * 0.52);
            prop.roll = (prop.roll + prop.angular_vel[2] * dt).clamp(-PI * 0.52, PI * 0.52);

            let ground_y = terrain.height_at(prop.pos[0], prop.pos[2]);
            if prop.pos[1] <= ground_y {
                prop.pos[1] = ground_y;
                if prop.vel[1] < -0.5 {
                    prop.vel[1] = -prop.vel[1] * spec.restitution;
                } else {
                    prop.vel[1] = 0.0;
                }
                let drag = (1.0 - spec.friction * 5.0 * dt).max(0.0);
                prop.vel[0] *= drag;
                prop.vel[2] *= drag;
                prop.angular_vel[0] *= drag;
                prop.angular_vel[2] *= drag;
            }
        }

        // Step ballistic debris shards with ground bounce & spin.
        for shard in &mut world.shards {
            shard.age_sec += dt;
            if shard.settled {
                continue;
            }

            shard.vel[1] -= GRAVITY_MPS2 * dt;
            shard.pos[0] += shard.vel[0] * dt;
            shard.pos[1] += shard.vel[1] * dt;
            shard.pos[2] += shard.vel[2] * dt;

            shard.yaw = wrap_angle(shard.yaw + shard.angular_vel[0] * dt);
            shard.pitch = wrap_angle(shard.pitch + shard.angular_vel[1] * dt);
            shard.roll = wrap_angle(shard.roll + shard.angular_vel[2] * dt);

            let ground_y = terrain.height_at(shard.pos[0], shard.pos[2]) + shard.radius;
            if shard.pos[1] <= ground_y {
                shard.pos[1] = ground_y;
                if shard.vel[1] < -0.35 {
                    shard.vel[1] = -shard.vel[1] * shard.restitution;
                } else {
                    shard.vel[1] = 0.0;
                }
                let drag = (1.0 - shard.friction * 6.0 * dt).max(0.0);
                shard.vel[0] *= drag;
                shard.vel[2] *= drag;
                for av in &mut shard.angular_vel {
                    *av *= drag;
                }
                if shard.vel[1].abs() < 0.05
                    && (shard.vel[0] * shard.vel[0] + shard.vel[2] * shard.vel[2]) < 0.02
                {
                    shard.vel = [0.0; 3];
                    shard.angular_vel = [0.0; 3];
                    shard.settled = true;
                }
            }
        }

        world.shards.retain(|s| s.age_sec < s.max_age_sec);
    }
}

// ---------------------------------------------------------------------------
// PedestrianReactionSystem: Horn/Screech Flinch, Dive-Away & Ragdoll Knockback
// ---------------------------------------------------------------------------

/// Ballistic ragdoll knockback state for pedestrians and rivals struck by a vehicle.
#[derive(Debug, Clone, Copy)]
pub struct RagdollImpulse {
    pub vel: [f32; 3],
    pub angular_vel: [f32; 3],
    pub tilt_pitch: f32,
    pub tilt_roll: f32,
    pub recovery_timer: f32,
    pub grounded: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum ReactionState {
    Calm,
    Flinching {
        timer_sec: f32,
        look_yaw: f32,
    },
    DivingAway {
        timer_sec: f32,
        scatter_vel: [f32; 3],
        dive_yaw: f32,
    },
    Ragdoll(RagdollImpulse),
}

#[derive(Debug, Clone)]
pub struct PedestrianActorState {
    pub id: u32,
    pub pos: [f32; 3],
    pub yaw: f32,
    pub reaction: ReactionState,
}

/// Manages pedestrian and rival reactive states (horn/screech flinch, dive-away scatter,
/// and vehicle-impact ragdoll knockback).
#[derive(Debug, Clone, Default)]
pub struct PedestrianReactionSystem {
    actors: Vec<PedestrianActorState>,
}

impl PedestrianReactionSystem {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_actor(&mut self, id: u32, pos: [f32; 3], yaw: f32) {
        if let Some(existing) = self.actors.iter_mut().find(|a| a.id == id) {
            existing.pos = pos;
            existing.yaw = yaw;
        } else {
            self.actors.push(PedestrianActorState {
                id,
                pos,
                yaw,
                reaction: ReactionState::Calm,
            });
        }
    }

    pub fn actors(&self) -> &[PedestrianActorState] {
        &self.actors
    }

    pub fn actor(&self, id: u32) -> Option<&PedestrianActorState> {
        self.actors.iter().find(|a| a.id == id)
    }

    /// Triggers proximity horn or tire-screech reactions:
    /// - Inner danger zone (`< radius * 0.65`) or high-speed screech triggers `DivingAway`
    ///   with a scatter vector perpendicular/radial away from the oncoming vehicle.
    /// - Outer zone triggers `Flinching` toward the sound source.
    pub fn trigger_horn_or_screech(
        &mut self,
        source_pos: [f32; 3],
        source_vel: [f32; 3],
        radius: f32,
        is_screech: bool,
    ) -> usize {
        let mut affected = 0usize;
        let r2 = radius * radius;
        let dive_r = if is_screech {
            radius * 0.85
        } else {
            radius * 0.65
        };
        let dive_r2 = dive_r * dive_r;
        let src_speed = len3(source_vel);
        let src_dir = if src_speed > 0.5 {
            normalize3([source_vel[0], 0.0, source_vel[2]])
        } else {
            [0.0, 0.0, 1.0]
        };

        for actor in &mut self.actors {
            if matches!(actor.reaction, ReactionState::Ragdoll(_)) {
                continue;
            }
            let dx = actor.pos[0] - source_pos[0];
            let dz = actor.pos[2] - source_pos[2];
            let d2 = dx * dx + dz * dz;
            if d2 > r2 {
                continue;
            }

            let away = normalize3([dx, 0.0, dz]);
            let look_yaw = (-dx).atan2(-dz);

            if d2 <= dive_r2 {
                // Combine radial away vector with perpendicular escape from vehicle travel line
                let side_sign = if (dx * src_dir[2] - dz * src_dir[0]) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let perp = [-src_dir[2] * side_sign, 0.0, src_dir[0] * side_sign];
                let scatter_dir = normalize3([
                    away[0] * 0.65 + perp[0] * 0.55,
                    0.0,
                    away[2] * 0.65 + perp[2] * 0.55,
                ]);
                let dive_speed = if is_screech { 6.2 } else { 5.2 };
                actor.reaction = ReactionState::DivingAway {
                    timer_sec: 0.95,
                    scatter_vel: [
                        scatter_dir[0] * dive_speed,
                        2.2,
                        scatter_dir[2] * dive_speed,
                    ],
                    dive_yaw: scatter_dir[0].atan2(scatter_dir[2]),
                };
            } else {
                actor.reaction = ReactionState::Flinching {
                    timer_sec: 0.65,
                    look_yaw,
                };
            }
            affected += 1;
        }
        affected
    }

    /// Evaluates vehicle collision against pedestrians/rivals, launching struck actors
    /// into `ReactionState::Ragdoll(RagdollImpulse)`.
    pub fn apply_vehicle_impact(
        &mut self,
        vehicle_pos: [f32; 3],
        vehicle_vel: [f32; 3],
        vehicle_radius: f32,
    ) -> usize {
        let speed = len3(vehicle_vel);
        if speed < 1.2 {
            return 0;
        }
        let hit_r = vehicle_radius + 0.45;
        let hit_r2 = hit_r * hit_r;
        let mut struck = 0usize;

        for actor in &mut self.actors {
            let dx = actor.pos[0] - vehicle_pos[0];
            let dz = actor.pos[2] - vehicle_pos[2];
            let d2 = dx * dx + dz * dz;
            if d2 > hit_r2 {
                continue;
            }
            let away = normalize3([dx, 0.0, dz]);
            let launch_speed = (speed * 0.85).clamp(3.0, 18.0);
            let impulse = RagdollImpulse {
                vel: [
                    away[0] * launch_speed * 0.5 + vehicle_vel[0] * 0.7,
                    (2.8 + speed * 0.28).min(8.5),
                    away[2] * launch_speed * 0.5 + vehicle_vel[2] * 0.7,
                ],
                angular_vel: [away[2] * 7.5, 2.5, -away[0] * 7.5],
                tilt_pitch: 0.0,
                tilt_roll: 0.0,
                recovery_timer: 2.8,
                grounded: false,
            };
            actor.reaction = ReactionState::Ragdoll(impulse);
            struck += 1;
        }
        struck
    }

    /// Advances dive-away, flinch, and ragdoll physics against `terrain.height_at`.
    pub fn step(&mut self, terrain: &AegeanTerrain, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        for actor in &mut self.actors {
            match &mut actor.reaction {
                ReactionState::Calm => {}
                ReactionState::Flinching {
                    timer_sec,
                    look_yaw,
                } => {
                    actor.yaw = *look_yaw;
                    *timer_sec -= dt;
                    if *timer_sec <= 0.0 {
                        actor.reaction = ReactionState::Calm;
                    }
                }
                ReactionState::DivingAway {
                    timer_sec,
                    scatter_vel,
                    dive_yaw,
                } => {
                    actor.yaw = *dive_yaw;
                    scatter_vel[1] -= GRAVITY_MPS2 * dt;
                    actor.pos[0] += scatter_vel[0] * dt;
                    actor.pos[1] += scatter_vel[1] * dt;
                    actor.pos[2] += scatter_vel[2] * dt;
                    let gy = terrain.height_at(actor.pos[0], actor.pos[2]);
                    if actor.pos[1] <= gy {
                        actor.pos[1] = gy;
                        scatter_vel[1] = 0.0;
                        let drag = (1.0 - 4.0 * dt).max(0.0);
                        scatter_vel[0] *= drag;
                        scatter_vel[2] *= drag;
                    }
                    *timer_sec -= dt;
                    if *timer_sec <= 0.0 {
                        actor.reaction = ReactionState::Calm;
                    }
                }
                ReactionState::Ragdoll(rag) => {
                    rag.vel[1] -= GRAVITY_MPS2 * dt;
                    actor.pos[0] += rag.vel[0] * dt;
                    actor.pos[1] += rag.vel[1] * dt;
                    actor.pos[2] += rag.vel[2] * dt;

                    rag.tilt_pitch =
                        (rag.tilt_pitch + rag.angular_vel[0] * dt).clamp(-PI * 0.5, PI * 0.5);
                    rag.tilt_roll =
                        (rag.tilt_roll + rag.angular_vel[2] * dt).clamp(-PI * 0.5, PI * 0.5);

                    let gy = terrain.height_at(actor.pos[0], actor.pos[2]);
                    if actor.pos[1] <= gy {
                        actor.pos[1] = gy;
                        rag.grounded = true;
                        if rag.vel[1] < -0.8 {
                            rag.vel[1] = -rag.vel[1] * 0.25;
                        } else {
                            rag.vel[1] = 0.0;
                        }
                        let drag = (1.0 - 5.5 * dt).max(0.0);
                        rag.vel[0] *= drag;
                        rag.vel[2] *= drag;
                        rag.angular_vel[0] *= drag;
                        rag.angular_vel[2] *= drag;
                    }
                    rag.recovery_timer -= dt;
                    if rag.recovery_timer <= 0.0 && rag.grounded {
                        actor.reaction = ReactionState::Calm;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawns_500_plus_props_and_builds_valid_meshes() {
        let terrain = AegeanTerrain::new(42);
        let layout = CityLayout::generate(&terrain, 42);
        let world = ReactivePropWorld::spawn(&terrain, &layout, 42);

        assert!(
            world.props.len() >= 500,
            "expected >= 500 spawned reactive props, got {}",
            world.props.len()
        );

        // Verify all 8 archetypes are present.
        for kind in ReactivePropKind::ALL {
            assert!(
                world.props.iter().any(|p| p.kind == kind),
                "missing prop archetype {:?}",
                kind
            );
        }

        // Verify procedural WorldVertex mesh bank builds non-empty, finite geometry.
        let bank = PropMeshBank::build();
        for (mesh_id, verts, indices) in &bank.meshes {
            assert!(!verts.is_empty(), "mesh {mesh_id} has no vertices");
            assert!(!indices.is_empty(), "mesh {mesh_id} has no indices");
            assert_eq!(
                indices.len() % 3,
                0,
                "mesh {mesh_id} indices not divisible by 3"
            );
            for v in verts {
                assert!(v.pos.iter().all(|c| c.is_finite()));
                assert!(v.normal.iter().all(|c| c.is_finite()));
            }
            for &ix in indices {
                assert!(
                    (ix as usize) < verts.len(),
                    "mesh {mesh_id} index out of bounds"
                );
            }
        }
    }

    #[test]
    fn vehicle_collision_shatters_amphorae_into_shards() {
        let terrain = AegeanTerrain::new(7);
        let mut world = ReactivePropWorld::empty(7);
        let ground_y = terrain.height_at(10.0, 10.0);
        world.push_prop(
            ReactivePropKind::TerracottaAmphora,
            [10.0, ground_y, 10.0],
            0.0,
            1.0,
        );

        let report = ChaosPropSolver::apply_vehicle_impact(
            &mut world,
            [9.2, ground_y + 0.4, 10.0],
            [14.0, 0.0, 0.0],
            1.2,
        );

        assert_eq!(report.props_shattered, 1);
        assert!(report.shards_spawned >= 6);
        assert_eq!(world.props[0].state, PropState::Shattered);
        assert_eq!(world.shards.len(), report.shards_spawned);

        // Verify DynamicMeshDraw emits shards instead of the shattered amphora.
        let mut draws = Vec::new();
        world.emit_draws([10.0, ground_y, 10.0], &mut draws);
        assert_eq!(draws.len(), world.shards.len());
        assert!(draws.iter().all(|d| d.mesh_id == MESH_ID_PROP_DEBRIS_SHARD));
    }

    #[test]
    fn ground_bounce_conserves_restitution_and_never_tunnels() {
        let terrain = AegeanTerrain::new(11);
        let mut world = ReactivePropWorld::empty(11);
        let x = 25.0;
        let z = 340.0;
        let ground_y = terrain.height_at(x, z);

        let restitution = 0.50;
        world.shards.push(PropDebrisShard {
            id: 1,
            pos: [x, ground_y + 2.0, z],
            vel: [1.5, -4.0, 0.0],
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            angular_vel: [2.0, 1.0, -1.5],
            scale: [1.0, 1.0, 1.0],
            restitution,
            friction: 0.6,
            radius: 0.12,
            tint: [0.8, 0.4, 0.2, 1.0],
            age_sec: 0.0,
            max_age_sec: 10.0,
            settled: false,
        });

        let mut saw_upward_bounce = false;
        let mut prev_vy = world.shards[0].vel[1];
        for _ in 0..120 {
            ChaosPropSolver::step(&mut world, &terrain, 1.0 / 60.0);
            let s = &world.shards[0];
            assert!(
                s.pos[1] >= terrain.height_at(s.pos[0], s.pos[2]) + s.radius - 1e-4,
                "shard tunneled below terrain"
            );
            if prev_vy < -0.5 && s.vel[1] > 0.0 {
                // Bounce upward speed must not exceed -restitution * impact_vy (energy conservation)
                assert!(
                    s.vel[1] <= -prev_vy * restitution + 0.15,
                    "bounce gained energy: prev_vy={prev_vy}, new_vy={}",
                    s.vel[1]
                );
                saw_upward_bounce = true;
            }
            prev_vy = s.vel[1];
        }
        assert!(saw_upward_bounce, "expected shard to bounce off terrain");
    }

    #[test]
    fn pedestrian_horn_scatter_and_ragdoll_knockback() {
        let terrain = AegeanTerrain::new(99);
        let mut sys = PedestrianReactionSystem::new();
        let y0 = terrain.height_at(100.0, 330.0);
        let y1 = terrain.height_at(108.0, 330.0);
        sys.register_actor(1, [100.0, y0, 330.0], 0.0);
        sys.register_actor(2, [108.0, y1, 330.0], 0.0);

        // Horn blast near actor 1 (within dive radius) and actor 2 (flinch radius)
        let affected = sys.trigger_horn_or_screech([97.0, y0, 330.0], [8.0, 0.0, 0.0], 12.0, false);
        assert_eq!(affected, 2);

        match sys.actor(1).unwrap().reaction {
            ReactionState::DivingAway { scatter_vel, .. } => {
                // Scatter velocity must push actor 1 away from the vehicle (+X or +/-Z)
                assert!(scatter_vel[0] > 0.0 || scatter_vel[2].abs() > 0.5);
            }
            other => panic!("expected DivingAway for actor 1, got {other:?}"),
        }
        assert!(matches!(
            sys.actor(2).unwrap().reaction,
            ReactionState::Flinching { .. }
        ));

        // Step a few frames so actor 1 physically moves away
        let start_pos = sys.actor(1).unwrap().pos;
        for _ in 0..10 {
            sys.step(&terrain, 1.0 / 60.0);
        }
        let moved_pos = sys.actor(1).unwrap().pos;
        let disp =
            ((moved_pos[0] - start_pos[0]).powi(2) + (moved_pos[2] - start_pos[2]).powi(2)).sqrt();
        assert!(
            disp > 0.2,
            "diving pedestrian should displace from horn hazard"
        );

        // Direct vehicle impact triggers RagdollImpulse
        let struck = sys.apply_vehicle_impact(moved_pos, [12.0, 0.0, 0.0], 1.2);
        assert_eq!(struck, 1);
        match sys.actor(1).unwrap().reaction {
            ReactionState::Ragdoll(rag) => {
                assert!(rag.vel[0] > 5.0);
                assert!(rag.vel[1] > 2.0);
            }
            other => panic!("expected Ragdoll for actor 1, got {other:?}"),
        }
    }
}
