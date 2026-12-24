// SPDX-License-Identifier: MPL-2.0
//! Original timber cabin, workshop furniture, and garden beds.

use super::scene_art::{
    empty_mesh, end_section, hash, insert_material_texture, material, surface_noise,
};
use super::{DecodedMap, MstInstanceJson, MstMaterialDefJson, ParsedFpmMesh, rock};
use bevy_math::{Vec2, Vec3};
use std::{collections::HashMap, f32::consts::TAU};

const CEDAR: &str = "Oxide Camp Smoked Cedar";
const SHAKES: &str = "Oxide Camp Oiled Shakes";
const SOIL: &str = "Oxide Camp Garden Soil";
const IRON: &str = "Oxide Camp Blackened Iron";
const WOOD_TEXTURE: &str = "generated/oxide/cedar";
const ROOF_TEXTURE: &str = "generated/oxide/oiled-cedar";
const SOIL_TEXTURE: &str = "generated/oxide/garden-soil";
const GRAIN_NORMAL: &str = "generated/oxide/cedar-relief";
const GRAIN_ORM: &str = "generated/oxide/cedar-orm";
const ROOF_ORM: &str = "generated/oxide/shakes-orm";
const IRON_TEXTURE: &str = "generated/oxide/blackened-iron";

pub(super) fn add_materials(
    materials: &mut HashMap<String, MstMaterialDefJson>,
    textures: &mut DecodedMap,
) {
    for (name, albedo, orm) in [
        (CEDAR, WOOD_TEXTURE, GRAIN_ORM),
        (SHAKES, ROOF_TEXTURE, ROOF_ORM),
    ] {
        materials.insert(
            name.to_owned(),
            MstMaterialDefJson {
                normal: Some(GRAIN_NORMAL.into()),
                orm: Some(orm.into()),
                ..material(albedo, 0.86, false)
            },
        );
    }
    materials.insert(
        IRON.to_owned(),
        MstMaterialDefJson {
            metallic: 0.74,
            ..material(IRON_TEXTURE, 0.68, false)
        },
    );
    materials.insert(SOIL.to_owned(), material(SOIL_TEXTURE, 0.95, false));
    wood_maps(textures);
    insert_material_texture(textures, IRON_TEXTURE, true, 128, |u, v| {
        let p = Vec2::new(u, v);
        let scale = surface_noise(p, 7, 6);
        let grain = surface_noise(p, 49, 52);
        let shade = 25.0 + scale * 33.0 + grain * 19.0;
        [shade as u8, (shade * 0.91) as u8, (shade * 0.83) as u8, 255]
    });
    insert_material_texture(textures, SOIL_TEXTURE, true, 64, |u, v| {
        let p = Vec2::new(u, v);
        let light = 0.45 + 0.36 * surface_noise(p, 13, 11) + 0.33 * surface_noise(p, 51, 49);
        [
            (91.0 * light) as u8,
            (72.0 * light) as u8,
            (54.0 * light) as u8,
            255,
        ]
    });
}

fn wood_maps(textures: &mut DecodedMap) {
    const SIDE: usize = 512;
    let mut relief = vec![0.0f32; SIDE * SIDE];
    let mut cedar = Vec::with_capacity(SIDE * SIDE * 4);
    let mut shakes = Vec::with_capacity(cedar.capacity());
    let mut cedar_orm = Vec::with_capacity(cedar.capacity());
    let mut shake_orm = Vec::with_capacity(cedar.capacity());
    for (i, height) in relief.iter_mut().enumerate() {
        let p = Vec2::new((i % SIDE) as f32, (i / SIDE) as f32) / SIDE as f32;
        let patina = surface_noise(p, 9, 4);
        let wander = (surface_noise(p, 5, 7) - 0.5) * 0.093;
        let mut grain_coord = p.x + wander;
        let mut knot = 0.0f32;
        for (center, width) in [(Vec2::new(0.28, 0.36), 0.14), (Vec2::new(0.73, 0.81), 0.10)] {
            let delta = p - center;
            let delta = delta - delta.round();
            let radius = (delta * Vec2::new(1.0, 0.58)).length();
            let falloff = (1.0 - radius / width).max(0.0).powi(2);
            grain_coord += delta.x.signum() * falloff * 0.036;
            knot = knot.max(falloff * (0.67 + 0.33 * (radius * 410.0).cos()));
        }
        let q = Vec2::new(grain_coord, p.y);
        let bands = surface_noise(q, 38, 4);
        let fibers = surface_noise(q, 192, 18);
        let fissures = (surface_noise(q, 86, 11) - 0.64).max(0.0) * 2.6;
        let saw = surface_noise(p, 15, 114);
        let weather = (patina * 0.76 + fibers * 0.24 - 0.43).clamp(0.0, 0.5) * 2.0;
        *height = bands * 0.41 + fibers * 0.42 + saw * 0.13 - fissures * 0.78 - knot * 1.0;
        let tone =
            59.0 + patina * 31.0 + bands * 37.0 + fibers * 29.0 - fissures * 49.0 - knot * 70.0;
        cedar.extend_from_slice(&[
            (tone + 14.0) as u8,
            (tone + 4.0 + weather * 9.0) as u8,
            (tone - 10.0 + weather * 16.0) as u8,
            255,
        ]);
        shakes.extend_from_slice(&[
            (tone * 0.66 + 2.0) as u8,
            (tone * 0.62 + weather * 9.0) as u8,
            (tone * 0.54 + weather * 13.0) as u8,
            255,
        ]);
        let occlusion = (255.0 - 104.0 * fissures - 45.0 * knot) as u8;
        let roughness = 175.0 + weather * 51.0 + fissures * 24.0 - knot * 38.0;
        cedar_orm.extend_from_slice(&[occlusion, roughness as u8, 0, 255]);
        shake_orm.extend_from_slice(&[occlusion, (roughness - 24.0) as u8, 0, 255]);
    }
    let mut normal = Vec::with_capacity(cedar.capacity());
    for y in 0..SIDE {
        for x in 0..SIDE {
            let at = |u, v| relief[(v % SIDE) * SIDE + u % SIDE];
            let n = Vec3::new(
                at(x + SIDE - 1, y) - at(x + 1, y),
                at(x, y + SIDE - 1) - at(x, y + 1),
                0.92,
            )
            .normalize();
            normal.extend(n.to_array().map(|v| (127.5 + 127.5 * v) as u8));
            normal.push(255);
        }
    }
    for (key, srgb, bytes) in [
        (WOOD_TEXTURE, true, cedar),
        (ROOF_TEXTURE, true, shakes),
        (GRAIN_NORMAL, false, normal),
        (GRAIN_ORM, false, cedar_orm),
        (ROOF_ORM, false, shake_orm),
    ] {
        textures.insert((key.to_owned(), srgb), (SIDE as u32, SIDE as u32, bytes));
    }
}

pub(super) fn mesh(
    instance: &MstInstanceJson,
    min: Vec3,
    max: Vec3,
) -> Option<(ParsedFpmMesh, Vec<&'static str>)> {
    build_kit_mesh(instance.mesh_id, min, max)
}

pub(super) fn build_kit_mesh(
    mesh_id: u32,
    min: Vec3,
    max: Vec3,
) -> Option<(ParsedFpmMesh, Vec<&'static str>)> {
    let mut kit = TimberMesh {
        min,
        size: max - min,
        mesh: empty_mesh(),
    };
    let mut materials = vec![CEDAR];
    match mesh_id {
        157 | 163 => kit.foundation(false),
        164 => kit.foundation(true),
        160 | 165 => kit.railing(),
        161 | 167 => kit.steps(),
        162 => kit.planks(0.0, 1.0, 1.0),
        166 => {
            kit.roof();
            materials[0] = SHAKES;
        }
        168 => kit.wall(None),
        169 => kit.wall(Some((0.0, 0.73))),
        170 => kit.gable(),
        171 => kit.wall(Some((0.33, 0.69))),
        105 | 108 | 115 => {
            kit.hearth(mesh_id == 115);
            return Some((kit.mesh, vec![rock::MATERIAL, IRON]));
        }
        103 | 117 | 132 => kit.workbench(),
        109 | 111 | 131 | 136 | 175 => kit.storage(mesh_id == 131),
        113 | 177..=180 => {
            kit.garden();
            return Some((kit.mesh, vec![CEDAR, SOIL]));
        }
        _ => return None,
    }
    end_section(&mut kit.mesh, 0);
    Some((kit.mesh, materials))
}

struct TimberMesh {
    min: Vec3,
    size: Vec3,
    mesh: ParsedFpmMesh,
}

impl TimberMesh {
    // Piece coordinates are normalized to the measured fit envelope.
    fn face(&mut self, points: &[Vec3], facing: Vec3, grain: usize, variation: Vec2) {
        let local: Vec<Vec3> = points
            .iter()
            .map(|&point| self.min + self.size * point)
            .collect();
        let cross = (local[1] - local[0]).cross(local[2] - local[0]);
        let reversed = cross.dot(facing) < 0.0;
        let normal = cross.normalize_or(facing) * if reversed { -1.0 } else { 1.0 };
        let normal_axis = normal.abs().max_position();
        let along = if normal_axis == grain {
            (normal_axis + 1) % 3
        } else {
            grain
        };
        let across = 3 - normal_axis - along;
        let base = self.mesh.positions.len() as u32;
        for point in local {
            self.mesh.positions.push(point.to_array());
            self.mesh.normals.push(normal.to_array());
            self.mesh.uvs.push([
                point[across] * 1.72 + variation.x,
                point[along] * 0.46 + variation.y,
            ]);
        }
        for i in 1..points.len() as u32 - 1 {
            let (a, b) = if reversed { (i + 1, i) } else { (i, i + 1) };
            self.mesh.indices.extend([base, base + a, base + b]);
        }
    }

    fn box_piece(&mut self, low: [f32; 3], high: [f32; 3]) {
        let low = Vec3::from_array(low);
        let high = Vec3::from_array(high);
        if (high - low).min_element() <= 0.0 {
            return;
        }
        let extent = (high - low) * self.size;
        let grain = extent.max_position();
        let center = (high + low) * 0.5;
        let outer = (high - low) * 0.5;
        let inset_m = (extent.min_element() * 0.20).min(0.012);
        let inner = outer - Vec3::splat(inset_m) / self.size.max(Vec3::splat(0.001));
        let variation = self.swatch();
        let p = |sign: Vec3, face: usize| {
            let mut edge = inner;
            edge[face] = outer[face];
            center + sign * edge
        };
        for face in 0..3 {
            let a = (face + 1) % 3;
            let b = (face + 2) % 3;
            for sign in [-1.0, 1.0] {
                let f = Vec3::AXES[face] * sign;
                let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
                    .map(|(u, v)| p(f + Vec3::AXES[a] * u + Vec3::AXES[b] * v, face));
                self.face(&corners, f, grain, variation);
            }
        }
        for a in 0..3 {
            for b in (a + 1)..3 {
                let c = Vec3::AXES[3 - a - b];
                for u in [-1., 1.] {
                    for v in [-1., 1.] {
                        let edge = Vec3::AXES[a] * u + Vec3::AXES[b] * v;
                        self.face(
                            &[
                                p(edge - c, a),
                                p(edge + c, a),
                                p(edge + c, b),
                                p(edge - c, b),
                            ],
                            edge.normalize(),
                            grain,
                            variation,
                        );
                    }
                }
            }
        }
        for x in [-1., 1.] {
            for y in [-1., 1.] {
                for z in [-1., 1.] {
                    let s = Vec3::new(x, y, z);
                    self.face(
                        &[p(s, 0), p(s, 1), p(s, 2)],
                        s.normalize(),
                        grain,
                        variation,
                    );
                }
            }
        }
    }

    fn rough_board(&mut self, low: [f32; 3], high: [f32; 3], weathering_m: f32) {
        self.sloped_board(low, high, weathering_m, 0.0);
    }

    fn sloped_board(&mut self, low: [f32; 3], high: [f32; 3], weathering_m: f32, pitch: f32) {
        let low = Vec3::from_array(low);
        let high = Vec3::from_array(high);
        let span = high - low;
        let extent = span * self.size;
        let grain = extent.max_position();
        let u = (grain + 1) % 3;
        let v = (grain + 2) % 3;
        let seed = self.mesh.positions.len() as u32;
        let variation = self.swatch();
        let sample = |axis: usize, station: usize, corner: usize| {
            hash(
                seed ^ ((corner + 1) as u32).wrapping_mul(0x761b)
                    ^ ((station + 1) as u32).wrapping_mul(0xa12d)
                    ^ ((axis + 1) as u32).wrapping_mul(0x9337),
            )
        };
        const STATIONS: [f32; 6] = [0.0, 0.08, 0.32, 0.63, 0.91, 1.0];
        // Irregular octagonal section. Each corner stays inside the nominal board
        // so interlocked panels and walking surfaces keep their measured envelope.
        let section = [
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 3),
            (3, 2),
            (3, 1),
            (2, 0),
            (1, 0),
        ];
        let rings: [[Vec3; 8]; STATIONS.len()] = std::array::from_fn(|station| {
            let at = STATIONS[station];
            section.map(|corner| {
                let mut p = low;
                let is_end = station == 0 || station == STATIONS.len() - 1;
                let chip = if is_end {
                    weathering_m / extent[grain]
                        * sample(grain, station, corner.0 + 4 * corner.1).powi(2)
                } else {
                    0.0
                };
                let t = (at + chip * (1.0 - 2.0 * at)).clamp(0.0, 1.0);
                p[grain] += span[grain] * t;
                for (axis, side) in [(u, corner.0), (v, corner.1)] {
                    let wear = (weathering_m / extent[axis]).min(0.19);
                    let cut = wear * (0.14 + 0.63 * sample(axis, station / 2, side));
                    let bevel =
                        wear * (0.34 + 0.48 * sample(axis, station, corner.0 + 4 * corner.1));
                    let side = [cut, cut + bevel, 1.0 - cut - bevel, 1.0 - cut][side];
                    p[axis] += span[axis] * side;
                }
                p.y += p.z * pitch;
                p
            })
        });
        let center = (low + high) * 0.5;
        let center_y = center.y + center.z * pitch;
        let center = center.with_y(center_y);
        self.face(&rings[0], -Vec3::AXES[grain], grain, variation);
        self.face(
            &rings[STATIONS.len() - 1],
            Vec3::AXES[grain],
            grain,
            variation,
        );
        for pair in rings.windows(2) {
            for i in 0..section.len() {
                let j = (i + 1) % section.len();
                let quad = [pair[0][i], pair[1][i], pair[1][j], pair[0][j]];
                let mut facing = (quad.iter().copied().sum::<Vec3>() * 0.25 - center) * self.size;
                facing[grain] = 0.0;
                self.face(&quad, facing, grain, variation);
            }
        }
    }

    fn swatch(&self) -> Vec2 {
        let seed = self.mesh.positions.len() as u32;
        Vec2::new(hash(seed ^ 0x88ad), hash(seed ^ 0x3185))
    }

    fn prism(&mut self, contour: &[Vec2], axis: usize, start: f32, end: f32) {
        let point = |p: Vec2, depth| match axis {
            0 => Vec3::new(depth, p.y, p.x),
            1 => Vec3::new(p.x, depth, p.y),
            _ => Vec3::new(p.x, p.y, depth),
        };
        let axis_normal = Vec3::AXES[axis];
        let a: Vec<_> = contour.iter().map(|&p| point(p, start)).collect();
        let b: Vec<_> = contour.iter().map(|&p| point(p, end)).collect();
        let center = a.iter().chain(&b).copied().sum::<Vec3>() * (0.5 / a.len() as f32);
        let variation = self.swatch();
        let grain = if axis == 0 { 1 } else { 0 };
        self.face(&a, -axis_normal, grain, variation);
        self.face(&b, axis_normal, grain, variation);
        for i in 0..a.len() {
            let j = (i + 1) % a.len();
            let face = [a[i], a[j], b[j], b[i]];
            self.face(
                &face,
                (face.into_iter().sum::<Vec3>() * 0.25 - center) * self.size,
                grain,
                variation,
            );
        }
    }

    fn planks(&mut self, low: f32, high: f32, width: f32) {
        for board in 0..11 {
            let z = board as f32 / 11.0;
            let end = z + (0.93 + 0.049 * hash(board ^ 0x3fce)) / 11.0;
            self.rough_board([0.0, low, z], [width, high, end], 0.010);
        }
    }

    fn foundation(&mut self, triangular: bool) {
        if triangular {
            self.prism(&[Vec2::ZERO, Vec2::Y, Vec2::new(1.0, 0.5)], 1, 0.62, 1.0);
            self.rough_board([0.01, 0.0, 0.43], [0.85, 0.64, 0.57], 0.018);
            self.rough_board([0.04, 0.0, 0.22], [0.18, 0.64, 0.79], 0.018);
        } else {
            self.planks(0.82, 1.0, 1.0);
            for x in [0.035, 0.84] {
                self.rough_board([x, 0.64, 0.01], [x + 0.125, 0.84, 0.99], 0.021);
                for z in [0.055, 0.815] {
                    self.rough_board([x, 0.0, z], [x + 0.125, 0.83, z + 0.13], 0.023);
                }
            }
        }
    }

    fn railing(&mut self) {
        for z in [0.035, 0.45, 0.88] {
            self.rough_board([0.10, 0.0, z], [0.90, 0.94, z + 0.09], 0.018);
        }
        for y in [0.36, 0.89] {
            self.rough_board([0.0, y, 0.0], [1.0, y + 0.11, 1.0], 0.013);
        }
    }

    fn steps(&mut self) {
        for step in 0..7 {
            let x = step as f32 / 7.0;
            let y = (step as f32 + 1.0) / 7.0;
            self.rough_board(
                [x, (y - 0.13).max(0.0), 0.0],
                [x + 1.0 / 7.0, y, 1.0],
                0.012,
            );
        }
        let stringer = [Vec2::ZERO, Vec2::new(1.0, 0.79), Vec2::ONE];
        for z in [0.09, 0.81] {
            self.prism(&stringer, 2, z, z + 0.10);
        }
    }

    fn roof(&mut self) {
        for course in 0..11 {
            let z0 = course as f32 / 11.0;
            let z1 = (z0 + 0.098).min(1.0);
            let offset = 0.055 * (hash(course ^ 0xaef0) - 0.5);
            let seam = if course % 2 == 0 {
                [0.32 + offset, 0.66 - offset]
            } else {
                [0.23 + offset, 0.56 - offset]
            };
            for (left, right) in [
                (0.0, seam[0]),
                (seam[0] + 0.005, seam[1]),
                (seam[1] + 0.005, 1.0),
            ] {
                self.sloped_board([left, 0.0, z0], [right, 0.080, z1], 0.018, 0.92);
            }
        }
    }

    fn wall(&mut self, opening: Option<(f32, f32)>) {
        let edge =
            |row: u32| (row as f32 / 12.0 + (hash(row ^ 0x90b2) - 0.5) * 0.041).clamp(0.0, 1.0);
        for row in 0..12u32 {
            let y0 = if row == 0 { 0.0 } else { edge(row) };
            let y1 = if row == 11 {
                1.0
            } else {
                edge(row + 1) - 0.003
            };
            let proud = (hash(row ^ 0x71a3) - 0.5) * 0.20;
            let left_end = 0.015 * hash(row ^ 0xfa4c).powi(2);
            let right_end = 1.0 - 0.015 * hash(row ^ 0x24e0).powi(2);
            let mut board = |start, end, offset: f32| {
                let depth = (proud + offset).clamp(-0.112, 0.112);
                self.rough_board([0.115 + depth, y0, start], [0.885 + depth, y1, end], 0.032);
            };
            if opening.is_some_and(|(bottom, top)| y1 > bottom && y0 < top) {
                board(left_end, 0.34, 0.015);
                board(0.66, right_end, -0.018);
            } else {
                let seam =
                    [0.29, 0.68, 0.44][row as usize % 3] + (hash(row ^ 0x59bd) - 0.5) * 0.093;
                board(left_end, seam, 0.015);
                board(seam + 0.003, right_end, -0.018);
            }
        }
        if let Some((bottom, top)) = opening {
            for z in [0.31, 0.66] {
                self.rough_board([0.0, bottom, z], [1.0, top, z + 0.03], 0.019);
            }
            self.rough_board([0.0, top, 0.30], [1.0, (top + 0.04).min(1.0), 0.70], 0.019);
            if bottom > 0.0 {
                self.rough_board([0.0, bottom - 0.035, 0.30], [1.0, bottom, 0.70], 0.016);
            }
        }
    }

    fn gable(&mut self) {
        for board in 0..14 {
            let start = board as f32 / 14.0;
            let end = start + (0.945 + 0.04 * hash(board ^ 0x5938)) / 14.0;
            let depth = (hash(board ^ 0x94af) - 0.5) * 0.08;
            let contour = [
                Vec2::new(start, 0.0),
                Vec2::new(end, 0.0),
                Vec2::new(end, end),
                Vec2::new(start, start.max(0.025)),
            ];
            self.prism(&contour, 0, 0.05 + depth, 0.95 + depth);
        }
    }

    fn workbench(&mut self) {
        for x in [0.07, 0.81] {
            for z in [0.10, 0.80] {
                self.rough_board([x, 0.0, z], [x + 0.12, 0.88, z + 0.10], 0.014);
            }
        }
        for z in [0.08, 0.82] {
            self.rough_board([0.09, 0.23, z], [0.91, 0.31, z + 0.07], 0.013);
        }
        for i in 0..5 {
            let z = i as f32 / 5.0;
            self.rough_board([0.0, 0.87, z], [1.0, 1.0, z + 0.198], 0.010);
        }
    }

    fn hearth(&mut self, chimney: bool) {
        if chimney {
            self.box_piece([0.06, 0.0, 0.12], [0.94, 0.065, 0.88]);
            for row in 0..21 {
                let y = 0.06 + row as f32 * 0.043;
                let mid = Vec2::new(0.50, 0.35);
                let width = if row < 5 {
                    0.42 - row as f32 * 0.018
                } else {
                    0.30
                };
                let radius = Vec2::new(width, width * 0.52);
                for stone in 0..10 {
                    if row < 3 && stone == 2 {
                        continue;
                    }
                    let a = (stone as f32 + 0.5 * (row % 2) as f32) * TAU / 10.0;
                    let b = a + TAU / 10.0 - 0.016;
                    let polar = |angle: f32, taper: f32| {
                        mid + Vec2::new(angle.cos(), angle.sin()) * radius * taper
                    };
                    let contour = [polar(a, 1.0), polar(b, 1.0), polar(b, 0.61), polar(a, 0.61)];
                    self.prism(&contour, 1, y, y + 0.041);
                }
            }
            for row in 0..4 {
                let y = 0.067 + row as f32 * 0.042;
                self.box_piece([0.10, y, 0.47], [0.33, y + 0.040, 0.88]);
                self.box_piece([0.67, y, 0.47], [0.90, y + 0.040, 0.88]);
            }
        } else {
            self.box_piece([0.01, 0.04, 0.04], [0.99, 0.27, 0.96]);
            for row in 0..3 {
                let y = 0.28 + row as f32 * 0.17;
                for x in [0.03, 0.72] {
                    for stone in 0..7 {
                        let z = (stone as f32 + 0.45 * (row % 2) as f32) * 0.128 + 0.045;
                        self.box_piece([x, y, z], [x + 0.25, y + 0.162, (z + 0.12).min(0.97)]);
                    }
                }
                self.box_piece([0.27, y, 0.07], [0.73, y + 0.162, 0.21]);
            }
        }
        end_section(&mut self.mesh, 0);
        let first_iron = self.mesh.indices.len();
        if chimney {
            self.box_piece([0.15, 0.235, 0.47], [0.85, 0.249, 0.89]);
            self.box_piece([0.21, 0.949, 0.17], [0.79, 0.969, 0.53]);
            self.box_piece([0.27, 0.969, 0.20], [0.73, 0.999, 0.50]);
            for x in [0.37, 0.46, 0.55, 0.64] {
                self.box_piece([x, 0.069, 0.81], [x + 0.019, 0.235, 0.85]);
            }
        } else {
            for i in 0..12 {
                let z = 0.23 + 0.059 * i as f32;
                self.box_piece([0.23, 0.57, z], [0.77, 0.62, z + 0.024]);
            }
            for x in [0.025, 0.71] {
                self.box_piece([x, 0.76, 0.035], [x + 0.27, 0.85, 0.965]);
            }
        }
        end_section(&mut self.mesh, first_iron);
    }

    fn storage(&mut self, open: bool) {
        self.box_piece([0.04, 0.0, 0.04], [0.96, 0.10, 0.96]);
        for y in [0.10, 0.32, 0.54, 0.76] {
            self.box_piece([0.025, y, 0.04], [0.12, y + 0.208, 0.96]);
            self.box_piece([0.88, y, 0.04], [0.975, y + 0.208, 0.96]);
            self.box_piece([0.12, y, 0.02], [0.88, y + 0.208, 0.115]);
            self.box_piece([0.12, y, 0.885], [0.88, y + 0.208, 0.98]);
        }
        for x in [0.0, 0.92] {
            for z in [0.0, 0.92] {
                self.box_piece([x, 0.04, z], [x + 0.08, 0.98, z + 0.08]);
            }
        }
        if !open {
            self.box_piece([0.0, 0.91, 0.0], [1.0, 1.0, 1.0]);
        }
    }

    fn garden(&mut self) {
        for x in [0.0, 0.93] {
            self.box_piece([x, 0.0, 0.0], [x + 0.07, 1.0, 1.0]);
        }
        for z in [0.0, 0.93] {
            self.box_piece([0.07, 0.0, z], [0.93, 1.0, z + 0.07]);
        }
        end_section(&mut self.mesh, 0);
        let start = self.mesh.indices.len();
        self.box_piece([0.07, 0.08, 0.07], [0.93, 0.77, 0.93]);
        for x in [0.18, 0.39, 0.60, 0.81] {
            self.box_piece([x - 0.028, 0.77, 0.12], [x + 0.028, 0.83, 0.88]);
        }
        end_section(&mut self.mesh, start);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn timber_kit_uses_rough_boards_inside_the_existing_fit() {
        for (id, size) in [
            (117, Vec3::new(1.81, 1.05, 0.85)),
            (162, Vec3::new(3.07, 0.22, 3.05)),
            (163, Vec3::new(3.06, 1.80, 3.07)),
            (166, Vec3::new(3.08, 3.59, 3.60)),
            (167, Vec3::new(2.05, 1.75, 1.75)),
            (168, Vec3::new(0.22, 3.05, 3.03)),
            (169, Vec3::new(0.23, 3.05, 3.06)),
        ] {
            let (mesh, _) = build_kit_mesh(id, Vec3::ZERO, size).expect("wheel mesh");
            let (low, high) = super::super::scene_art::mesh_bounds(&mesh);
            assert!(
                low.cmpge(Vec3::splat(-1e-5)).all() && high.cmple(size + Vec3::splat(1e-5)).all(),
                "{id}"
            );
            assert!((high - low).cmpge(size * 0.90).all(), "{id}");
            assert!(
                mesh.normals
                    .iter()
                    .copied()
                    .map(Vec3::from_array)
                    .all(|normal| normal.is_normalized())
            );
            if id == 168 {
                let face_depths: HashSet<_> = mesh
                    .positions
                    .iter()
                    .zip(&mesh.normals)
                    .filter(|(_, normal)| normal[0] > 0.94)
                    .map(|(pos, _)| (pos[0] * 1000.0).round() as u32)
                    .collect();
                assert!(
                    face_depths.len() > 20,
                    "wall needs visible variation across plank faces"
                );
                let (again, _) = build_kit_mesh(id, Vec3::ZERO, size).unwrap();
                assert_eq!(mesh.positions, again.positions);
                assert_eq!(mesh.indices, again.indices);
            }
        }
    }
}
