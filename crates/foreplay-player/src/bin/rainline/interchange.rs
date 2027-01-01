// SPDX-License-Identifier: MPL-2.0
//! Native Rainline valley fixture for Causeway's grade-separated road families.

mod shoulder;
mod shoulder_drive;
mod tunnel;

use super::interchange_replay::{DRIVE_DT, DrivePose, replay_interchange_with_tunnel};
use super::{Mesh, Vertex, View, World, flora, graphics, ground, scans, water};
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_core::seed_tree_pcg::{SeedTreeRng, splitmix64};
use foreplay_ir::flora_recipe::FloraRecipe;
use foreplay_terrain::roads::{
    interchange::{CookedInterchange, InterchangeSpec, SupportId},
    road_family::{Paint, RoadFamily},
};
use std::{error::Error, fmt::Write, path::Path};

const ASPHALT: u32 = 32;
const PAINT: u32 = 33;
const CONCRETE: u32 = 34;
const METAL: u32 = 35;
const CAR: u32 = 36;
pub const SURFACE_MAX: u32 = shoulder::LITTER_SURFACE;

const VALLEY_MIN: Vec2 = Vec2::new(-756.0, -354.0);
const VALLEY_COLUMNS: usize = 757;
const VALLEY_ROWS: usize = 355;
const VALLEY_STEP_M: f32 = 2.0;
pub(super) const CREEK: Vec3 = Vec3::new(370.0, -5.0, -111.0);
const VEHICLE_PATH: &str = "port_mounts/mrsdaisy/rain-601-assemblies.glb";
const TUNNEL_GATE_Z_M: f32 = 180.0;

fn smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn noise(p: Vec2) -> f32 {
    let cell = p.floor().as_ivec2();
    let x = smooth(0.0, 1.0, p.x - cell.x as f32);
    let z = smooth(0.0, 1.0, p.y - cell.y as f32);
    let hash = |i: i32, j: i32| {
        (splitmix64(((i as u32 as u64) << 32) | j as u32 as u64) >> 40) as f32 / 16777216.0
    };
    let sw = hash(cell.x, cell.y);
    let se = hash(cell.x + 1, cell.y);
    let nw = hash(cell.x, cell.y + 1);
    let ne = hash(cell.x + 1, cell.y + 1);
    (sw + (se - sw) * x) * (1.0 - z) + (nw + (ne - nw) * x) * z
}

fn valley_height(p: Vec2) -> f32 {
    let creek = p - CREEK.xz();
    let flank_noise = noise(p * Vec2::new(0.005, 0.012));
    let bend = 30.0 * (p.x * 0.0088).sin() + (flank_noise - 0.5) * 37.0;
    let left = -p.y + bend;
    let right = p.y - bend * 0.41;
    let flare = smooth(32.0, 172.0, left) * (7.0 + 31.0 * flank_noise);
    let ridge = smooth(78.0, 282.0, right) * (36.0 + noise(p * Vec2::new(0.008, 0.006)) * 64.0);
    let drainage = 1.0 - (2.0 * noise(p * Vec2::new(0.023, 0.016)) - 1.0).abs();
    let strata = (noise(p * 0.053) - 0.52) * 4.7 + (noise(p * 0.163) - 0.5) * 1.15;
    let bottom = -1.7 + (noise(p * 0.017) - 0.5) * 3.3 + strata * 0.43;
    let upland = bottom + flare + ridge * (0.65 + 0.46 * drainage) + strata;
    let creek_mix =
        (1.0 - smooth(25.0, 49.0, creek.x.abs())) * (1.0 - smooth(49.0, 70.0, creek.y.abs()));
    let creek_bed = ground::terrain_height(creek.x, creek.y) + CREEK.y;
    upland + creek_mix * (creek_bed - upland)
}

#[derive(Clone, Copy)]
struct Grade {
    distance_m: f32,
    y: f32,
}

struct Terrain {
    grade: Vec<Grade>,
    height: Vec<f32>,
}

impl Terrain {
    fn cook(road: &CookedInterchange) -> Self {
        let mut grade = vec![
            Grade {
                distance_m: f32::INFINITY,
                y: 0.0
            };
            VALLEY_COLUMNS * VALLEY_ROWS
        ];
        for surface in &road.surfaces {
            for indices in surface.indices.chunks_exact(3) {
                let [a, b, c] = [indices[0], indices[1], indices[2]]
                    .map(|index| surface.vertices[index as usize]);
                // The overpass remains an independent deck above the valley.
                let bridge_span =
                    surface.id == SupportId::Overpass && (a.z + b.z + c.z).abs() < 108.0;
                if bridge_span {
                    continue;
                }
                let base = a.xz();
                let ab = b.xz() - base;
                let ac = c.xz() - base;
                let area = ab.perp_dot(ac);
                if area.abs() < 1e-6 {
                    continue;
                }
                let low = Self::cell(a.xz().min(b.xz()).min(c.xz()));
                let high = Self::cell(a.xz().max(b.xz()).max(c.xz()) + VALLEY_STEP_M);
                for row in low.1..=high.1 {
                    for column in low.0..=high.0 {
                        let delta = Self::point(column, row) - base;
                        let u = delta.perp_dot(ac) / area;
                        let v = ab.perp_dot(delta) / area;
                        if u >= -0.0001 && v >= -0.0001 && u + v <= 1.0001 {
                            let y = a.y + u * (b.y - a.y) + v * (c.y - a.y);
                            let cell = &mut grade[row * VALLEY_COLUMNS + column];
                            if cell.distance_m != 0.0 || y < cell.y {
                                *cell = Grade { distance_m: 0.0, y };
                            }
                        }
                    }
                }
            }
        }
        // A two-pass chamfer transform supplies a shoulder grading distance
        // and the nearest at-grade support elevation on the same fixed grid.
        for reverse in [false, true] {
            for index in 0..grade.len() {
                let index = if reverse {
                    grade.len() - index - 1
                } else {
                    index
                };
                let x = index % VALLEY_COLUMNS;
                let z = index / VALLEY_COLUMNS;
                let mut nearest = grade[index];
                let sign = if reverse { -1 } else { 1 };
                for (dx, dz, factor) in [
                    (-sign, 0, 1.0),
                    (0, -sign, 1.0),
                    (-sign, -sign, std::f32::consts::SQRT_2),
                    (sign, -sign, std::f32::consts::SQRT_2),
                ] {
                    let nx = x as isize + dx;
                    let nz = z as isize + dz;
                    if nx >= 0
                        && nz >= 0
                        && nx < VALLEY_COLUMNS as isize
                        && nz < VALLEY_ROWS as isize
                    {
                        let source = grade[nz as usize * VALLEY_COLUMNS + nx as usize];
                        let distance_m = source.distance_m + factor * VALLEY_STEP_M;
                        if distance_m < nearest.distance_m {
                            nearest = Grade {
                                distance_m,
                                ..source
                            };
                        }
                    }
                }
                grade[index] = nearest;
            }
        }
        let height = grade
            .iter()
            .enumerate()
            .map(|(index, grade)| {
                let p = Self::point(index % VALLEY_COLUMNS, index / VALLEY_COLUMNS);
                let natural_height = valley_height(p);
                let cut_width = 16.0 + ((natural_height - grade.y) * 0.67).clamp(0.0, 23.0);
                let outer = smooth(2.5, cut_width, grade.distance_m);
                let shoulder = grade.y - 0.085 - smooth(1.5, 7.0, grade.distance_m) * 0.88;
                let verge = shoulder::relief(p, grade.distance_m, grade.y, natural_height);
                tunnel::host_height(p, shoulder + outer * (natural_height - shoulder) + verge)
            })
            .collect();
        Self { grade, height }
    }

    fn cell(p: Vec2) -> (usize, usize) {
        let uv = ((p - VALLEY_MIN) / VALLEY_STEP_M).floor();
        (
            (uv.x as usize).min(VALLEY_COLUMNS - 1),
            (uv.y as usize).min(VALLEY_ROWS - 1),
        )
    }

    fn point(x: usize, z: usize) -> Vec2 {
        VALLEY_MIN + Vec2::new(x as f32, z as f32) * VALLEY_STEP_M
    }

    fn distance(&self, p: Vec2) -> f32 {
        let (x, z) = Self::cell(p + VALLEY_STEP_M * 0.5);
        self.grade[z * VALLEY_COLUMNS + x].distance_m
    }

    fn signed_height(&self, p: Vec2) -> f32 {
        let (x, z) = Self::cell(p);
        let i = z * VALLEY_COLUMNS + x;
        let dx = usize::from(x + 1 < VALLEY_COLUMNS);
        let dz = usize::from(z + 1 < VALLEY_ROWS) * VALLEY_COLUMNS;
        let [u, v] = ((p - Self::point(x, z)) / VALLEY_STEP_M)
            .clamp(Vec2::ZERO, Vec2::ONE)
            .to_array();
        let a = self.height[i];
        let b = self.height[i + dx];
        let c = self.height[i + dz];
        let d = self.height[i + dx + dz];
        // Interpolate on the same diagonal as the baked terrain indices.
        if u + v <= 1.0 {
            a + (b - a) * u + (c - a) * v
        } else {
            d + (c - d) * (1.0 - u) + (b - d) * (1.0 - v)
        }
    }

    fn normal(&self, p: Vec2) -> Vec3 {
        let x = Vec2::new(VALLEY_STEP_M, 0.0);
        let z = Vec2::new(0.0, VALLEY_STEP_M);
        Vec3::new(
            self.signed_height(p - x) - self.signed_height(p + x),
            2.0 * VALLEY_STEP_M,
            self.signed_height(p - z) - self.signed_height(p + z),
        )
        .normalize_or(Vec3::Y)
    }

    fn mesh(&self) -> Mesh {
        let mut mesh = Mesh {
            vertices: Vec::with_capacity(self.height.len()),
            indices: Vec::new(),
        };
        for (index, &height) in self.height.iter().enumerate() {
            let p = Self::point(index % VALLEY_COLUMNS, index / VALLEY_COLUMNS);
            let normal = self.normal(p);
            let crease = noise(Vec2::new(p.x * 0.033 + height * 0.52, p.y * 0.045));
            let stone = self.grade[index].distance_m > 6.0 && normal.y < 0.74 + crease * 0.13;
            let color = if stone {
                [0.155, 0.138, 0.118]
            } else {
                [0.095, 0.115, 0.055]
            };
            mesh.vertices.push(Vertex::new(
                Vec3::new(p.x, height, p.y),
                normal,
                color,
                u32::from(stone),
            ));
        }
        for z in 0..VALLEY_ROWS as u32 - 1 {
            for x in 0..VALLEY_COLUMNS as u32 - 1 {
                let a = z * VALLEY_COLUMNS as u32 + x;
                let b = a + 1;
                let c = a + VALLEY_COLUMNS as u32;
                let d = c + 1;
                mesh.indices.extend([a, c, b, b, c, d]);
            }
        }
        mesh
    }
}

fn dress(terrain: &Terrain, road: &CookedInterchange, woodland: &scans::Woodland, mesh: &mut Mesh) {
    let mut rng = SeedTreeRng::from_seed(0x9511_2183);
    let occupies_road = |p: Vec2, margin: f32| {
        if terrain.distance(p) <= margin {
            return true;
        }
        p.x.abs() < 18.0 && p.y.abs() < 160.0 && road.sample_below(p, 12.0).is_some()
    };
    for index in 0..1250 {
        let x = rng.range_f32(-685.0, 685.0);
        let z = rng.range_f32(-316.0, 316.0);
        let p = Vec2::new(x, z);
        let near_road = terrain.distance(p);
        let stand = noise(p * 0.026 + Vec2::new(2.3, 5.5));
        if occupies_road(p, 9.0)
            || rng.range_f32(0.05, 0.82) > stand
            || (p - CREEK.xz()).length() < 61.0
            || terrain.normal(p).y < 0.76
        {
            continue;
        }
        let scale = rng.range_f32(0.67, 1.13);
        let tree = if near_road < 25.0 && index % 4 == 0 {
            &woodland.beeches[1]
        } else {
            &woodland.beeches[2]
        };
        scans::place(
            mesh,
            tree,
            Vec3::new(x, terrain.signed_height(p) - 0.20, z),
            Quat::from_rotation_y(rng.range_f32(0.0, std::f32::consts::TAU)),
            Vec3::new(scale * 0.88, scale, scale * 0.93),
            Vec3::new(
                0.84 + stand * 0.15,
                0.91 + stand * 0.13,
                0.80 + stand * 0.12,
            ),
        );
    }
    for index in 0..1600 {
        let z = rng.range_f32(-175.0, 175.0);
        let p = Vec2::new(rng.range_f32(-652.0, 652.0), z);
        let distance = terrain.distance(p);
        if occupies_road(p, 2.9) || distance > 43.0 || (p - CREEK.xz()).length() < 50.0 {
            continue;
        }
        let patch = noise(p * 0.25);
        let grade = terrain.normal(p);
        let rock = grade.y < 0.87 || patch > 0.64;
        let scale = if rock {
            rng.range_f32(0.38, 2.25)
        } else {
            rng.range_f32(0.31, 1.04)
        };
        let source = if rock {
            &woodland.rocks[index % woodland.rocks.len()]
        } else if patch > 0.42 {
            &woodland.ferns[index % woodland.ferns.len()]
        } else {
            &woodland.herbs[index % woodland.herbs.len()]
        };
        let orientation =
            Quat::from_rotation_arc(Vec3::Y, grade.lerp(Vec3::Y, 0.43).normalize_or(Vec3::Y))
                * Quat::from_rotation_y(rng.range_f32(0.0, std::f32::consts::TAU));
        scans::place(
            mesh,
            source,
            Vec3::new(p.x, terrain.signed_height(p) - 0.11 * scale, p.y),
            orientation,
            Vec3::new(scale, scale * 0.87, scale),
            Vec3::new(0.88, 0.92, 0.81),
        );
    }
}

fn dress_verges(
    terrain: &Terrain,
    woodland: &scans::Woodland,
    mesh: &mut Mesh,
) -> Result<(), String> {
    let mut rng = SeedTreeRng::from_seed(0x88a1_27de);
    let mut cut = Mesh::default();
    ground::rock_cut(&mut cut, &woodland.ferns)?;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for vertex in &cut.vertices {
        let point = Vec3::from_array(vertex.position);
        min = min.min(point);
        max = max.max(point);
    }
    let center = min.midpoint(max).with_y(min.y);
    translate(&mut cut, -center);

    let cuts: [(f32, f32, f32, f32); 8] = [
        (-391.0, -34.0, -1.57, 0.69),
        (-182.0, -48.0, -1.57, 0.92),
        (-119.0, -69.0, -2.05, 0.58),
        (31.0, 58.0, std::f32::consts::PI, 0.91),
        (-28.0, 88.0, -0.20, 0.70),
        (246.0, -53.0, -1.57, 0.72),
        (354.0, -38.0, -1.63, 0.94),
        (419.0, -46.0, -1.40, 0.64),
    ];
    let mut exposed_cuts = 0;
    for (x, z, heading, scale) in cuts {
        let p = Vec2::new(x, z);
        let angle = Quat::from_rotation_y(heading);
        let scale = Vec3::new(0.76, 0.73, 1.60) * scale;
        if cut.vertices.iter().step_by(8).any(|vertex| {
            let point = p + (angle * (Vec3::from_array(vertex.position) * scale)).xz();
            terrain.distance(point) < 4.0
        }) {
            continue;
        }
        let root = Vec3::new(x, terrain.signed_height(p) - 1.2, z);
        scans::place(mesh, &cut, root, angle, scale, Vec3::new(0.89, 0.91, 0.83));
        exposed_cuts += 1;
    }

    let groves = [
        (-421.0, -35.0),
        (-365.0, -36.0),
        (-212.0, -44.0),
        (-169.0, -53.0),
        (-125.0, -67.0),
        (-71.0, -96.0),
        (-41.0, -34.0),
        (34.0, -35.0),
        (26.0, 41.0),
        (-23.0, 56.0),
        (37.0, 75.0),
        (-30.0, 104.0),
        (163.0, -64.0),
        (210.0, -45.0),
        (275.0, -35.0),
        (332.0, -34.0),
        (379.0, -32.0),
        (437.0, -36.0),
        (487.0, -32.0),
        (514.0, 40.0),
    ];
    let mut verge_trees = 0;
    for (grove, (x, z)) in groves.into_iter().enumerate() {
        let center = Vec2::new(x, z);
        let mut planted = Vec::<Vec2>::new();
        for index in 0..25 {
            let p = center + Vec2::new(rng.range_f32(-22.0, 22.0), rng.range_f32(-13.0, 13.0));
            let normal = terrain.normal(p);
            if terrain.distance(p) < 6.0
                || normal.y < 0.76
                || planted.iter().any(|tree| tree.distance_squared(p) < 21.0)
            {
                continue;
            }
            planted.push(p);
            verge_trees += 1;
            let reference = if (grove % 3 == 0 && index == 2) || index == 8 {
                &woodland.trees[(index + grove) % woodland.trees.len()]
            } else if index % 5 == 0 {
                &woodland.beeches[1]
            } else {
                &woodland.beeches[2]
            };
            let height = rng.range_f32(10.0, 17.0) * if index % 8 == 0 { 1.16 } else { 1.0 };
            let size = height / scans::height(reference).max(0.5);
            let yaw = Quat::from_rotation_y(rng.range_f32(0.0, std::f32::consts::TAU));
            let lean =
                Quat::from_rotation_arc(Vec3::Y, normal.lerp(Vec3::Y, 0.79).normalize_or(Vec3::Y));
            scans::place(
                mesh,
                reference,
                Vec3::new(p.x, terrain.signed_height(p) - 0.15, p.y),
                lean * yaw,
                Vec3::new(
                    size * rng.range_f32(0.83, 1.07),
                    size,
                    size * rng.range_f32(0.88, 1.14),
                ),
                Vec3::new(0.77, 0.89, 0.73) * rng.range_f32(0.91, 1.12),
            );
        }
        for index in 0..167 {
            let p = center + Vec2::new(rng.range_f32(-27.0, 27.0), rng.range_f32(-17.0, 17.0));
            let road_gap = terrain.distance(p);
            if !(1.9..34.0).contains(&road_gap) {
                continue;
            }
            let floor = Vec3::new(p.x, terrain.signed_height(p) - 0.045, p.y);
            let patch = noise(p * 0.54 + Vec2::splat(4.75));
            if index % 5 == 0 && road_gap > 4.0 {
                let variants = if patch > 0.63 {
                    &woodland.rocks
                } else if patch > 0.39 {
                    &woodland.ferns
                } else {
                    &woodland.herbs
                };
                let asset = &variants[(grove + index) % variants.len()];
                let scale = rng.range_f32(0.39, 1.83);
                scans::place(
                    mesh,
                    asset,
                    floor,
                    Quat::from_rotation_y(rng.range_f32(0.0, std::f32::consts::TAU)),
                    Vec3::new(scale * 1.18, scale * 0.85, scale),
                    Vec3::new(0.82, 0.91, 0.76),
                );
            } else if patch > 0.29 {
                let long = smooth(2.0, 8.0, road_gap);
                let size = rng.range_f32(0.15, 0.41) * (0.68 + long * 0.57);
                flora::verge_sedges(mesh, floor, size, rng.next_u64());
            }
        }
    }
    eprintln!(
        "Rainline roadside: {exposed_cuts} RockForge cuts and {verge_trees} verge trees clear of pavement"
    );
    Ok(())
}

fn road_mesh(roads: &CookedInterchange) -> Mesh {
    let mut mesh = Mesh::default();
    for road in &roads.surfaces {
        let base = mesh.vertices.len() as u32;
        let mut normals = vec![Vec3::ZERO; road.vertices.len()];
        for tri in road.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| road.vertices[i as usize]);
            let normal = (b - a).cross(c - a);
            let oriented = normal * if normal.y < 0.0 { -1.0 } else { 1.0 };
            for index in tri {
                normals[*index as usize] += oriented;
            }
            let [i, j, k] = [tri[0] + base, tri[1] + base, tri[2] + base];
            mesh.indices
                .extend(if normal.y < 0.0 { [i, k, j] } else { [i, j, k] });
        }
        mesh.vertices
            .extend(road.vertices.iter().enumerate().map(|(index, &point)| {
                Vertex::new(
                    point,
                    normals[index].normalize_or(Vec3::Y),
                    [road.pavement_weights[index], 0.44, 0.0],
                    ASPHALT,
                )
            }));
        for marking in &road.markings {
            let color = match marking.paint {
                Paint::Yellow => [0.67, 0.46, 0.057],
                _ => [0.63, 0.63, 0.55],
            };
            let base = mesh.vertices.len() as u32;
            mesh.vertices.extend(marking.vertices.iter().map(|&p| {
                Vertex::new(p + Vec3::Y * 0.001, Vec3::Y, color, PAINT).with_uv(0.63, 0.0)
            }));
            for tri in marking.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| marking.vertices[i as usize]);
                let [i, j, k] = [tri[0] + base, tri[1] + base, tri[2] + base];
                mesh.indices.extend(if (b - a).cross(c - a).y < 0.0 {
                    [i, k, j]
                } else {
                    [i, j, k]
                });
            }
        }
    }
    mesh
}

fn face(mesh: &mut Mesh, points: [Vec3; 4], color: [f32; 3], surface: u32, roughness: f32) {
    let normal = (points[1] - points[0])
        .cross(points[2] - points[0])
        .normalize_or(Vec3::Y);
    let start = mesh.vertices.len() as u32;
    mesh.vertices.extend(
        points.map(|point| Vertex::new(point, normal, color, surface).with_uv(roughness, 0.0)),
    );
    mesh.indices
        .extend([start, start + 1, start + 2, start, start + 2, start + 3]);
}

#[derive(Clone, Copy)]
struct Finish {
    color: [f32; 3],
    surface: u32,
    roughness: f32,
}

impl Finish {
    fn face(self, mesh: &mut Mesh, points: [Vec3; 4]) {
        face(mesh, points, self.color, self.surface, self.roughness);
    }

    fn beam(self, mesh: &mut Mesh, a: Vec3, b: Vec3, width: f32, thickness: f32) {
        let tangent = (b - a).normalize_or(Vec3::X);
        let across = tangent.cross(Vec3::Y).normalize_or(Vec3::Z) * (width * 0.5);
        let up = across.normalize_or(Vec3::Z).cross(tangent) * (thickness * 0.5);
        let corners = [a, b].map(|point| {
            [
                point - across - up,
                point + across - up,
                point + across + up,
                point - across + up,
            ]
        });
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.face(
                mesh,
                [corners[0][i], corners[1][i], corners[1][j], corners[0][j]],
            );
        }
        self.face(mesh, corners[0]);
        self.face(
            mesh,
            [corners[1][3], corners[1][2], corners[1][1], corners[1][0]],
        );
    }
}

const BRIDGE: Finish = Finish {
    color: [0.31, 0.29, 0.251],
    surface: CONCRETE,
    roughness: 0.87,
};
const GIRDER: Finish = Finish {
    color: [0.091, 0.114, 0.120],
    surface: METAL,
    roughness: 0.47,
};
const GALVANIZED: Finish = Finish {
    color: [0.29, 0.312, 0.307],
    surface: METAL,
    roughness: 0.43,
};
const RETRO_WHITE: Finish = Finish {
    color: [0.69, 0.69, 0.61],
    surface: PAINT,
    roughness: 0.66,
};

fn structure(road: &CookedInterchange, terrain: &Terrain, mesh: &mut Mesh) {
    let deck = |x: f32, z: f32| {
        road.sample_below(Vec2::new(x, z), 9.0)
            .filter(|hit| hit.id == SupportId::Overpass)
            .map(|hit| hit.position_m)
    };
    for start_z in -37..37 {
        let (z, next) = (start_z as f32, start_z as f32 + 1.0);
        let (Some(a), Some(b)) = (deck(0.0, z), deck(0.0, next)) else {
            continue;
        };
        BRIDGE.beam(mesh, a - Vec3::Y * 0.255, b - Vec3::Y * 0.255, 11.36, 0.40);
        for x in [-3.71, -1.24, 1.24, 3.71] {
            let offset = Vec3::new(x, -0.77, 0.0);
            GIRDER.beam(mesh, a + offset, b + offset, 0.36, 0.75);
            GIRDER.beam(
                mesh,
                a + offset - Vec3::Y * 0.34,
                b + offset - Vec3::Y * 0.34,
                0.74,
                0.13,
            );
        }
        for x in [-5.35, 5.35] {
            if let (Some(a), Some(b)) = (deck(x, z), deck(x, next)) {
                BRIDGE.beam(mesh, a + Vec3::Y * 0.39, b + Vec3::Y * 0.39, 0.37, 0.79);
                GALVANIZED.beam(mesh, a + Vec3::Y * 0.97, b + Vec3::Y * 0.97, 0.16, 0.13);
                if start_z % 3 == 0 {
                    GALVANIZED.beam(mesh, a + Vec3::Y * 0.79, a + Vec3::Y * 1.02, 0.13, 0.13);
                }
            }
        }
    }
    for z in [-34.2, 0.0, 34.2] {
        let Some(top) = deck(0.0, z) else {
            continue;
        };
        let head = top - Vec3::Y * 1.31;
        BRIDGE.beam(
            mesh,
            head - Vec3::X * 5.37,
            head + Vec3::X * 5.37,
            1.08,
            0.75,
        );
        for x in [-3.9, 3.9] {
            let floor = terrain.signed_height(Vec2::new(x, z)) - 0.1;
            let pillar = Vec3::new(x, floor, z);
            BRIDGE.beam(mesh, pillar, pillar.with_y(head.y), 0.98, 1.06);
            BRIDGE.beam(mesh, pillar, pillar + Vec3::Y * 0.45, 1.43, 1.48);
        }
    }

    for direction in [-1.0, 1.0] {
        for (low, high) in [(-625_i32, -482), (-252, 252), (482, 625)] {
            let mut previous = None;
            for ix in (low..=high).step_by(4) {
                let x = ix as f32;
                let desired = if direction < 0.0 {
                    SupportId::Eastbound
                } else {
                    SupportId::Westbound
                };
                let edge = (15..=107).rev().find_map(|iz| {
                    let p = Vec2::new(x, direction * iz as f32 * 0.25);
                    road.sample_below(p, 1.4)
                        .filter(|hit| hit.id == desired)
                        .map(|hit| hit.position_m)
                });
                let Some(edge) = edge else {
                    previous = None;
                    continue;
                };
                let footing = edge + Vec3::Z * direction * 0.22;
                let crown = footing + Vec3::Y * 0.72;
                GALVANIZED.beam(mesh, footing - Vec3::Y * 0.19, crown, 0.12, 0.14);
                if let Some(last) = previous {
                    GALVANIZED.beam(mesh, last, crown, 0.14, 0.28);
                    GALVANIZED.beam(
                        mesh,
                        last - Vec3::Y * 0.08,
                        crown - Vec3::Y * 0.08,
                        0.20,
                        0.06,
                    );
                }
                if ix.rem_euclid(12) == 0 {
                    RETRO_WHITE.beam(mesh, crown - Vec3::Z * direction * 0.08, crown, 0.11, 0.12);
                }
                previous = Some(crown);
            }
        }
    }
    // Roadside direction boards stand outside the end of the paved taper.
    let sign = Finish {
        color: [0.016, 0.15, 0.094],
        surface: PAINT,
        roughness: 0.57,
    };
    for (x, z, direction) in [(-432.0, -28.5, -1.0), (432.0, 28.5, 1.0)] {
        let y = terrain.signed_height(Vec2::new(x, z));
        let base = Vec3::new(x, y, z);
        let top = base + Vec3::Y * 4.3;
        GALVANIZED.beam(
            mesh,
            base - Vec3::Z * 1.32,
            top - Vec3::Z * 1.32,
            0.15,
            0.15,
        );
        GALVANIZED.beam(
            mesh,
            base + Vec3::Z * 1.32,
            top + Vec3::Z * 1.32,
            0.15,
            0.15,
        );
        sign.beam(
            mesh,
            top - Vec3::Z * 1.77,
            top + Vec3::Z * 1.77,
            0.087,
            1.75,
        );
        let point = |y, z| top + Vec3::new(direction * 0.049, y, z * direction);
        let triangle = [point(0.57, -1.19), point(0.06, 0.01), point(-0.47, -1.19)];
        let normal = Vec3::X * direction;
        let base = mesh.vertices.len() as u32;
        mesh.vertices.extend(
            triangle.map(|point| {
                Vertex::new(point, normal, RETRO_WHITE.color, PAINT).with_uv(0.61, 0.0)
            }),
        );
        mesh.indices.extend([base, base + 1, base + 2]);
        RETRO_WHITE.face(
            mesh,
            [
                point(0.18, -1.21),
                point(0.18, 1.17),
                point(-0.07, 1.17),
                point(-0.07, -1.21),
            ],
        );
    }
}

fn translate(mesh: &mut Mesh, translation: Vec3) {
    for vertex in &mut mesh.vertices {
        vertex.position = (Vec3::from_array(vertex.position) + translation).to_array();
        if vertex.hinge_axis != 0 && vertex.surface != flora::HORNBEAM_BARK {
            vertex.hinge = (Vec3::from_array(vertex.hinge) + translation).to_array();
        }
    }
}

fn assemble(
    cooked: &CookedInterchange,
    woodland: scans::Woodland,
    litter: &Mesh,
) -> Result<(World, tunnel::TunnelReceipt, shoulder::ShoulderStats), String> {
    let terrain = Terrain::cook(cooked);
    let mut solid = terrain.mesh();
    let tunnel = tunnel::carve(&terrain, cooked, &mut solid)?;
    solid.append(road_mesh(cooked));
    structure(cooked, &terrain, &mut solid);
    dress(&terrain, cooked, &woodland, &mut solid);
    dress_verges(&terrain, &woodland, &mut solid)?;
    let shoulder = shoulder::dress(cooked, &terrain, &woodland, litter, &mut solid);
    let (mut forest, mut hero) =
        flora::build(&woodland, &FloraRecipe::rainline_hero(), &[], false)?;
    ground::dress(&mut forest, &woodland.rocks, &woodland.ferns);
    translate(&mut forest, CREEK);
    translate(&mut hero.flora, CREEK);
    translate(&mut hero.control, CREEK);
    hero.root += CREEK;
    solid.append(forest);
    let obstacles = ground::river_obstacles()?;
    let (mut water, mut lips) = water::Creek::build(&obstacles)?.render()?;
    for mut obstacle in obstacles {
        translate(&mut obstacle, CREEK);
        solid.append(obstacle);
    }
    translate(&mut water, CREEK);
    for lip in &mut lips {
        lip.pos_q[0] += CREEK.x;
        lip.pos_q[1] += CREEK.y;
        lip.pos_q[2] += CREEK.z;
    }
    solid.validate()?;
    water.validate()?;
    Ok((
        World {
            solid,
            hero,
            water,
            mud: None,
            lips,
            bank_film: water::bank_film::BankFilm::dry(),
            river_floes: None,
            scan_layers: woodland.layers,
            reach: None,
        },
        tunnel,
        shoulder,
    ))
}

pub(super) fn vehicle() -> Result<(Mesh, std::path::PathBuf), String> {
    let path = std::env::var_os("FP_FERNBANK_601_GLB")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(VEHICLE_PATH)
        });
    let bytes = std::fs::read(&path)
        .map_err(|error| format!("read RainGame 601 {}: {error}", path.display()))?;
    let mesh = read_vehicle_glb_bytes(&bytes)
        .map_err(|error| format!("open RainGame 601 {}: {error}", path.display()))?;
    Ok((mesh, path))
}

fn read_vehicle_glb_bytes(bytes: &[u8]) -> Result<Mesh, String> {
    let document = foreplay_assets::parse_gltf_from_slice_checked(bytes)
        .map_err(|error| error.to_string())?;
    let blob = document
        .blob
        .as_ref()
        .ok_or("RainGame 601 has no embedded GLB buffer")?;
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .ok_or("RainGame 601 GLB has no scene")?;
    let mut mesh = Mesh::default();
    for node in scene.nodes() {
        read_vehicle_node(node, Mat4::IDENTITY, blob, &mut mesh)?;
    }
    mesh.validate()?;
    let min_y = mesh
        .vertices
        .iter()
        .map(|v| v.position[1])
        .reduce(f32::min)
        .ok_or("RainGame 601 has no model vertices")?;
    let axles_center = Vec3::new(0.0, -min_y, 1.762);
    translate(&mut mesh, axles_center);
    Ok(mesh)
}

fn read_vehicle_node(
    node: gltf::Node<'_>,
    parent: Mat4,
    blob: &[u8],
    mesh: &mut Mesh,
) -> Result<(), String> {
    let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    let normal_transform = transform.inverse().transpose();
    if let Some(node_mesh) = node.mesh() {
        for primitive in node_mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                return Err("RainGame 601 has a non-triangle primitive".into());
            }
            let reader = primitive.reader(|buffer| match buffer.source() {
                gltf::buffer::Source::Bin => Some(blob),
                gltf::buffer::Source::Uri(_) => None,
            });
            let positions = reader
                .read_positions()
                .ok_or("RainGame 601 primitive has no positions")?;
            let normals = reader
                .read_normals()
                .ok_or("RainGame 601 primitive has no normals")?;
            let material = primitive.material().pbr_metallic_roughness();
            let [r, g, b, _] = material.base_color_factor();
            let start = mesh.vertices.len() as u32;
            mesh.vertices.extend(positions.zip(normals).map(|(p, n)| {
                Vertex::new(
                    transform.transform_point3(Vec3::from_array(p)),
                    normal_transform
                        .transform_vector3(Vec3::from_array(n))
                        .normalize_or(Vec3::Y),
                    [r, g, b],
                    CAR,
                )
                .with_uv(material.roughness_factor(), material.metallic_factor())
            }));
            if let Some(indices) = reader.read_indices() {
                mesh.indices
                    .extend(indices.into_u32().map(|index| start + index));
            } else {
                mesh.indices.extend(start..mesh.vertices.len() as u32);
            }
        }
    }
    for child in node.children() {
        read_vehicle_node(child, transform, blob, mesh)?;
    }
    Ok(())
}

pub(super) fn model_at(mesh: &Mesh, transform: Mat4) -> Mesh {
    let vertices = mesh
        .vertices
        .iter()
        .copied()
        .map(|mut vertex| {
            vertex.position = transform
                .transform_point3(Vec3::from_array(vertex.position))
                .to_array();
            vertex.normal = transform
                .transform_vector3(Vec3::from_array(vertex.normal))
                .normalize_or(Vec3::Y)
                .to_array();
            vertex
        })
        .collect();
    Mesh {
        vertices,
        indices: mesh.indices.clone(),
    }
}

fn replay_camera(pose: DrivePose, gate: &str) -> View {
    let forward = pose.forward().with_y(0.0).normalize_or(Vec3::X);
    let side = forward.cross(Vec3::Y);
    let p = pose.model_origin;
    if gate == "overpass" {
        View {
            eye: p - forward * 9.8 + side * 5.9 + Vec3::Y * 4.2,
            target: p + forward * 10.5 - Vec3::Y * 1.5,
            fov: 62.0,
        }
    } else {
        let (trailing, lateral, elevation, lead) = match gate {
            "exit" | "entry" | "merge" => (7.7, 1.7, 2.25, 14.0),
            "underpass" => (9.2, -0.9, 2.42, 16.0),
            "tunnel" => (4.6, -1.0, 2.3, 10.0),
            "tunnel-portal" => (20.0, -3.0, 3.6, 6.0),
            "tunnel-exit" => (4.5, -0.7, 2.25, 11.0),
            "shoulder-rumble" => (5.0, -2.4, 1.15, 8.0),
            _ => (7.4, 1.35, 2.1, 19.0),
        };
        View {
            eye: p - forward * trailing + side * lateral + Vec3::Y * elevation,
            target: p + forward * lead + Vec3::Y * 0.86,
            fov: 58.0,
        }
    }
}

pub(super) fn capture(output: &Path, selection: &str) -> Result<(), Box<dyn Error>> {
    let families: &[(&str, RoadFamily)] = match selection {
        "both" => &[
            ("divided-highway", RoadFamily::DividedHighway),
            ("freeway", RoadFamily::Freeway),
        ],
        "divided-highway" => &[("divided-highway", RoadFamily::DividedHighway)],
        "freeway" => &[("freeway", RoadFamily::Freeway)],
        _ => return Err("interchange family must be both, freeway, or divided-highway".into()),
    };
    let (vehicle, vehicle_path) = vehicle()?;
    let (litter, litter_layer) = shoulder::litter_asset()?;
    let atlases = graphics::InterchangeAtlases::default();
    for &(family, kind) in families {
        let output = output.join(family);
        let cooked = CookedInterchange::cook(InterchangeSpec {
            family: kind,
            origin_m: Vec3::ZERO,
            heading_rad: 0.0,
        })?;
        eprintln!("Rainline {family}: verifying the native wheel replay");
        let mut reports = replay_interchange_with_tunnel(&cooked, TUNNEL_GATE_Z_M)?;
        let shoulder_label = if kind == RoadFamily::Freeway {
            "freeway"
        } else {
            "highway"
        };
        let (shoulder_report, shoulder_drive) = shoulder_drive::verify(&cooked, shoulder_label)?;
        reports.push(shoulder_report);
        eprintln!("Rainline {family}: assembling the woodland valley and rendering replay frames");
        let mut woodland = scans::Woodland::load()?;
        woodland.layers.push(litter_layer.clone());
        let (world, tunnel, shoulder) = assemble(&cooked, woodland, &litter)?;
        let triangle_count = world.solid.indices.len() / 3;
        let lip_count = world.lips.len();
        let mut renderer =
            graphics::Graphics::offscreen_interchange(&world, 1440, 900, CREEK.y, &atlases)?;
        drop(world);
        let adapter = renderer.adapter();
        let mut receipt = format!(
            "map=Rainline interchange valley\nfamily={family}\nadapter={} backend={:?}\nvehicle={} triangles={}\nworld_triangles={triangle_count}\nNeptune_lips={lip_count}\nthrough_lanes_per_direction={}\nsupports={}\nconnections={}\n",
            adapter.name,
            adapter.backend,
            vehicle_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy(),
            vehicle.indices.len() / 3,
            cooked.through_lanes_per_direction,
            cooked.surfaces.len(),
            cooked.connections.len(),
        );
        write!(receipt, "{tunnel}")?;
        writeln!(receipt, "{shoulder}")?;
        write!(receipt, "{shoulder_drive}")?;
        let mut overview_pose = None;
        for report in reports {
            let directory = output.join(&report.route_name);
            report.write_evidence(&directory)?;
            for (gate, pose) in &report.captures {
                let eastbound_review = report.route_name.contains("-eastbound-")
                    && matches!(
                        gate.as_str(),
                        "underpass" | "approach" | "exit" | "entry" | "merge"
                    );
                if !matches!(
                    gate.as_str(),
                    "overpass" | "tunnel" | "tunnel-exit" | "shoulder-rumble"
                ) && !eastbound_review
                {
                    continue;
                }
                let pose = *pose;
                if gate == "overpass" {
                    overview_pose = Some(pose);
                }
                renderer.set_interchange_vehicle(&model_at(&vehicle, pose.model_matrix()));
                let camera = replay_camera(pose, gate);
                let image = renderer.capture(camera, pose.tick as f32 * DRIVE_DT)?;
                image.save(directory.join(format!("{gate}.png")))?;
                writeln!(
                    receipt,
                    "{}/{gate}.png tick={} speed_kmh={:.2} position={:?}",
                    report.route_name,
                    pose.tick,
                    pose.speed_mps * 3.6,
                    pose.position
                )?;
                if gate == "tunnel" {
                    renderer
                        .capture(
                            replay_camera(pose, "tunnel-portal"),
                            pose.tick as f32 * DRIVE_DT,
                        )?
                        .save(directory.join("tunnel-portal.png"))?;
                    writeln!(
                        receipt,
                        "{}/tunnel-portal.png tick={} speed_kmh={:.2} position={:?}",
                        report.route_name,
                        pose.tick,
                        pose.speed_mps * 3.6,
                        pose.position
                    )?;
                }
            }
        }
        let pose =
            overview_pose.ok_or("interchange replay has no verified overpass camera gate")?;
        renderer.set_interchange_vehicle(&model_at(&vehicle, pose.model_matrix()));
        renderer
            .capture(
                View {
                    eye: Vec3::new(-298.0, 268.0, -260.0),
                    target: Vec3::new(0.0, 0.0, 3.0),
                    fov: 56.0,
                },
                pose.tick as f32 * DRIVE_DT,
            )?
            .save(output.join("overview.png"))?;
        writeln!(
            receipt,
            "overview.png geometry=matched-family-view vehicle_tick={}",
            pose.tick
        )?;
        std::fs::write(output.join("receipt.txt"), &receipt)?;
        print!("{receipt}");
    }
    Ok(())
}

#[cfg(test)]
mod glb_guard_tests {
    use super::read_vehicle_glb_bytes;

    fn minimal_glb(json: &[u8]) -> Vec<u8> {
        let padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + padded_len;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(padded_len as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(json);
        out.resize(total_len, b' ');
        out
    }

    #[test]
    fn vehicle_rejects_malformed_total_len_underflow_without_panic() {
        let mut bad = minimal_glb(br#"{"asset":{"version":"2.0"}}"#);
        bad[8..12].copy_from_slice(&8u32.to_le_bytes());
        let err = read_vehicle_glb_bytes(&bad)
            .expect_err("total_len=8 < 12 must return Err without panicking");
        assert!(err.contains("total_len"), "{err}");
    }
}
