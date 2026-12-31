// SPDX-License-Identifier: MPL-2.0
//! The film uses the existing X-Tricky bicycle and Andreas GLBs as local donors.
//! Rigid part IDs and measured anchors follow X-Tricky's src/bicycles/catalog.js.

#[path = "donors/pose.rs"]
mod pose;

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_assets::{GlbPrimitiveMode, LoadedGlbAsset, load_glb_or_gltf_bytes};
use image::RgbaImage;

use super::camera::{FilmFrame, View};
use super::{Mesh, Vertex};

const FRONT: Vec3 = Vec3::new(0.0, -0.189, -0.692);
const REAR: Vec3 = Vec3::new(0.0, -0.207, 0.665);
const GRIP: Vec3 = Vec3::new(0.34, 0.568, -0.289);
const CRANK: Vec3 = Vec3::new(0.0, -0.2016, 0.1913);
/// Middle of a pedal from the crank axle: out, up to its top, and along.
const PEDAL: Vec3 = Vec3::new(0.1345, 0.0105, 0.191);
const STEER_PIVOT: Vec3 = Vec3::new(0.0, 0.39, -0.424);
const FRONT_RADIUS: f32 = 0.371;
const REAR_RADIUS: f32 = 0.3525;

const FRONT_PARTS: &[usize] = &[30, 31, 32, 33, 34, 35, 36, 37, 46, 47, 48];
const REAR_PARTS: &[usize] = &[
    38, 39, 40, 41, 42, 43, 44, 45, 50, 51, 52, 80, 81, 82, 83, 84,
];
const STEER_PARTS: &[usize] = &[
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 54, 55, 56, 57, 58, 59,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Frame,
    Front,
    Rear,
    Steering,
    Cranks,
    PedalLeft,
    PedalRight,
}

#[derive(Debug)]
struct Rigid {
    part: Part,
    mesh: Mesh,
}

#[derive(Debug)]
struct DonorAsset {
    glb: LoadedGlbAsset,
    palette: Vec<Option<RgbaImage>>,
}

impl DonorAsset {
    fn load(path: &Path, reduce: bool) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let glb = load_glb_or_gltf_bytes(&bytes)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let source = foreplay_assets::parse_gltf_from_slice_checked(&bytes)
            .map_err(|error| error.to_string())?;
        let blob = source
            .blob
            .as_deref()
            .ok_or_else(|| format!("{} has no GLB payload", path.display()))?;
        let mut cache = HashMap::<usize, RgbaImage>::new();
        let mut palette = Vec::with_capacity(glb.materials.len());
        for material in source.materials() {
            let Some(binding) = material.pbr_metallic_roughness().base_color_texture() else {
                palette.push(None);
                continue;
            };
            let source = binding.texture().source();
            let color = match cache.entry(source.index()) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let gltf::image::Source::View { view, .. } = source.source() else {
                        return Err(format!(
                            "{} contains external material images",
                            path.display()
                        ));
                    };
                    let payload = blob
                        .get(view.offset()..view.offset().saturating_add(view.length()))
                        .ok_or_else(|| {
                            format!("{} contains an invalid material range", path.display())
                        })?;
                    let image = image::load_from_memory(payload).map_err(|error| {
                        format!("{} image {}: {error}", path.display(), source.index())
                    })?;
                    let image = if reduce {
                        image.thumbnail(768, 768)
                    } else {
                        image
                    };
                    entry.insert(image.into_rgba8())
                }
            };
            palette.push(Some(color.clone()));
        }
        Ok(Self { glb, palette })
    }

    fn color(&self, material: Option<usize>, coordinates: [f32; 2]) -> ([f32; 3], &str) {
        let Some((index, mat)) =
            material.and_then(|index| self.glb.materials.get(index).map(|mat| (index, mat)))
        else {
            return ([0.5; 3], "");
        };
        let mut color = [1.0; 3];
        if let Some(image) = &self.palette[index] {
            let x = (coordinates[0].rem_euclid(1.0) * image.width() as f32) as u32 % image.width();
            let y =
                (coordinates[1].rem_euclid(1.0) * image.height() as f32) as u32 % image.height();
            let [r, g, b, _] = image.get_pixel(x, y).0;
            color = [r, g, b].map(|value| f32::from(value) / 255.0);
        }
        for (channel, factor) in color.iter_mut().zip(mat.base_color_factor) {
            *channel *= encode_srgb(factor);
        }
        (color, mat.name.as_deref().unwrap_or_default())
    }
}

#[allow(missing_debug_implementations)]
pub struct Donors {
    bike: Vec<Rigid>,
    rider: pose::Rider,
    rider_albedo: RgbaImage,
}

impl Donors {
    pub fn load(bike: &Path, rider: &Path) -> Result<Self, String> {
        let bike = read_bike(&DonorAsset::load(bike, true)?)?;
        let (rider, rider_albedo) = pose::Rider::load(DonorAsset::load(rider, false)?)?;
        if !bike.iter().any(|mesh| mesh.part == Part::Front)
            || !bike.iter().any(|mesh| mesh.part == Part::Rear)
        {
            return Err("bike GLB is missing the expected X-Tricky V10 wheel assemblies".into());
        }
        eprintln!(
            "Donors: {} bike triangles after assembly cook · {} rider triangles",
            bike.iter()
                .map(|rig| rig.mesh.indices.len() / 3)
                .sum::<usize>(),
            rider.triangles()
        );
        eprintln!(
            "Andreas original albedo: {}x{} · per-pixel UV",
            rider_albedo.width(),
            rider_albedo.height()
        );
        Ok(Self {
            bike,
            rider,
            rider_albedo,
        })
    }

    pub fn rider_albedo(&self) -> &RgbaImage {
        &self.rider_albedo
    }

    pub fn pose(&self, frame: &FilmFrame, output: &mut Mesh) {
        output.vertices.clear();
        output.indices.clear();
        let forward = frame.mounted.map_or_else(
            || (frame.front - frame.rear).normalize_or_zero(),
            |mount| mount.forward,
        );
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        // His arms tip the bike about the line where the tyres stand.
        let rock = Quat::from_axis_angle(forward, frame.rider.rock);
        let tipped = |point: Vec3| frame.rear + rock * (point - frame.rear);
        let roll = rock * Quat::from_axis_angle(forward, frame.lean);
        let right = roll * right;
        let up = right.cross(forward);
        let basis = Mat3::from_cols(right, up, -forward);
        let [hub_front, hub_rear] = frame.mounted.map_or_else(
            || {
                [
                    frame.front + up * FRONT_RADIUS,
                    frame.rear + up * REAR_RADIUS,
                ]
            },
            |mount| mount.hubs.map(tipped),
        );
        let chassis = frame
            .mounted
            .map_or((hub_front + hub_rear) * 0.5, |mount| {
                tipped(mount.chassis)
            });
        let origin = chassis - basis * ((FRONT + REAR) * 0.5);
        let bike = Mat4::from_mat3_translation(basis, origin);
        let steer = Quat::from_axis_angle(Vec3::new(0.0, 0.955, 0.298).normalize(), -frame.steer);
        let spin = frame.mounted.map_or(
            [frame.station / FRONT_RADIUS, frame.station / REAR_RADIUS],
            |mount| mount.spin,
        );
        // The model rests with the right foot in front, and runs along -Z.
        let crank = Quat::from_rotation_x(std::f32::consts::PI - frame.rider.crank);
        let feet = pose::feet(&frame.rider);
        let pedal = |side: usize| {
            let axle = CRANK + Vec3::Z * [PEDAL.z, -PEDAL.z][side];
            let turned = CRANK + crank * (axle - CRANK);
            Mat4::from_translation(turned)
                * Mat4::from_rotation_x(-feet.toes_down[side])
                * Mat4::from_translation(-axle)
        };
        let steering = around(STEER_PIVOT, steer);
        for part in &self.bike {
            let transform = match part.part {
                Part::Frame => bike,
                Part::Front => wheel(bike, FRONT, hub_front, steer, spin[0]),
                Part::Rear => wheel(bike, REAR, hub_rear, Quat::IDENTITY, spin[1]),
                Part::Steering => bike * steering,
                Part::Cranks => bike * around(CRANK, crank),
                Part::PedalLeft => bike * pedal(0),
                Part::PedalRight => bike * pedal(1),
            };
            append(output, &part.mesh, transform);
        }
        self.rider.posed(
            frame.view == View::Pov,
            frame,
            &feet,
            steering,
            bike,
            output,
        );
    }
}

fn encode_srgb(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

fn around(pivot: Vec3, rotation: Quat) -> Mat4 {
    Mat4::from_rotation_translation(rotation, pivot - rotation * pivot)
}

fn wheel(base: Mat4, pivot: Vec3, hub: Vec3, steer: Quat, spin: f32) -> Mat4 {
    let mut oriented = base * Mat4::from_quat(steer * Quat::from_rotation_x(-spin));
    oriented.w_axis = (hub - oriented.transform_vector3(pivot)).extend(1.0);
    oriented
}

fn append(output: &mut Mesh, input: &Mesh, model: Mat4) {
    let start = output.vertices.len() as u32;
    output.vertices.extend(input.vertices.iter().map(|vertex| {
        Vertex::new(
            model.transform_point3(Vec3::from_array(vertex.position)),
            model.transform_vector3(Vec3::from_array(vertex.normal)),
            vertex.color,
            vertex.material,
        )
    }));
    output
        .indices
        .extend(input.indices.iter().map(|index| start + index));
}

fn read_bike(asset: &DonorAsset) -> Result<Vec<Rigid>, String> {
    let scene = &asset.glb;
    let matrices = scene.compute_node_world_matrices();
    let mut output = Vec::new();
    for node in &scene.nodes {
        let Some(mesh_index) = node.mesh_index else {
            continue;
        };
        let mesh = &scene.meshes[mesh_index];
        let part = if FRONT_PARTS.contains(&mesh_index) {
            Part::Front
        } else if REAR_PARTS.contains(&mesh_index) {
            Part::Rear
        } else if STEER_PARTS.contains(&mesh_index) || mesh_index >= 124 {
            Part::Steering
        } else if (67..=74).contains(&mesh_index) {
            Part::Cranks
        } else if (95..=96).contains(&mesh_index) {
            Part::PedalRight
        } else if (97..=98).contains(&mesh_index) {
            Part::PedalLeft
        } else {
            Part::Frame
        };
        let model = matrices[node.index];
        let normal = model.inverse().transpose();
        let mut geometry = Mesh::default();
        for primitive in &mesh.primitives {
            if primitive.mode != GlbPrimitiveMode::Triangles {
                return Err("unsupported non-triangle bicycle primitive".into());
            }
            let start = geometry.vertices.len() as u32;
            geometry
                .vertices
                .extend(
                    primitive
                        .positions
                        .iter()
                        .enumerate()
                        .map(|(index, &point)| {
                            let (mut color, name) = asset.color(
                                primitive.material_index,
                                primitive.uvs.get(index).copied().unwrap_or_default(),
                            );
                            let material = if name.contains("Wheel_1")
                                || name.contains("Cable")
                                || name.contains("Seat")
                            {
                                color = color.map(|channel| channel.max(0.09));
                                14.0
                            } else if name.contains("Frame") || name.contains("Orange") {
                                17.0
                            } else {
                                color = color.map(|channel| channel.max(0.055));
                                13.0
                            };
                            let unit_normal = primitive
                                .normals
                                .get(index)
                                .copied()
                                .unwrap_or([0.0, 1.0, 0.0]);
                            Vertex::new(
                                model.transform_point3(Vec3::from_array(point)),
                                normal
                                    .transform_vector3(Vec3::from_array(unit_normal))
                                    .normalize_or_zero(),
                                color,
                                material,
                            )
                        }),
                );
            if let Some(indices) = &primitive.indices {
                geometry
                    .indices
                    .extend(indices.iter().map(|index| start + index));
            } else {
                geometry
                    .indices
                    .extend(start..geometry.vertices.len() as u32);
            }
        }
        if !geometry.indices.is_empty() {
            output.push(Rigid {
                part,
                mesh: cluster_geometry(geometry),
            });
        }
    }
    Ok(output)
}

fn cluster_geometry(source: Mesh) -> Mesh {
    let mut output = Mesh::default();
    let mut lookup = HashMap::new();
    let remap: Vec<_> = source
        .vertices
        .into_iter()
        .map(|vertex| {
            let pos = vertex.position.map(|value| (value / 0.002).round() as i32);
            let normal = vertex.normal.map(|value| (value * 4.0).round() as i32);
            let key = (pos, normal, vertex.material as u8);
            *lookup.entry(key).or_insert_with(|| {
                let index = output.vertices.len() as u32;
                output.vertices.push(vertex);
                index
            })
        })
        .collect();
    for triangle in source.indices.chunks_exact(3) {
        let [a, b, c] = [
            remap[triangle[0] as usize],
            remap[triangle[1] as usize],
            remap[triangle[2] as usize],
        ];
        if a != b && b != c && c != a {
            output.indices.extend_from_slice(&[a, b, c]);
        }
    }
    output
}
