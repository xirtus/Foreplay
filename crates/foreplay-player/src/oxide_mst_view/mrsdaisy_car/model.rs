// SPDX-License-Identifier: MPL-2.0

use super::super::{DynColorVertex, OxideCollisionWorld, mrsdaisy_road};
use super::{Assembly, View, spec};
use bevy_math::{Mat4, Quat, Vec3, Vec4};
use foreplay_gameplay::vehicle::{
    damage::{Damage, Pane, PartKind},
    mesh::{self, PartId, RenderMaterial},
    spec::VehicleSpec,
};
use std::path::PathBuf;
use std::sync::OnceLock;

const CHASSIS: Vec3 = Vec3::new(0.0, 0.4855, 1.762);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    Body,
    Panel(PartKind),
    Wheel(u8),
    Link(Assembly),
}

struct Piece {
    group: Group,
    glass: Option<Vec<Pane>>,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    indices: Vec<u32>,
    color: [f32; 4],
    metallic: f32,
}
pub(super) struct Model {
    pieces: Vec<Piece>,
    panel_pivots: [Vec3; 6],
    windshield_cracks: Vec<(Vec3, Vec3)>,
}

pub(super) fn saloon() -> Option<&'static Model> {
    static CAR: OnceLock<Option<Model>> = OnceLock::new();
    CAR.get_or_init(|| {
        let mount = "port_mounts/mrsdaisy/rain-601-assemblies.glb";
        let path = std::env::var_os("OXIDE_MRSDAISY_GLB")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::current_dir()
                    .ok()?
                    .ancestors()
                    .map(|d| d.join(mount))
                    .find(|p| p.is_file())
            })
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../..")
                    .join(mount)
            });
        let file = std::fs::read(path).ok()?;
        Model::read(&file)
    })
    .as_ref()
}

fn convert(p: Vec3) -> Vec3 {
    Vec3::new(-p.x, p.y, -p.z) - CHASSIS
}
fn direct(v: Vec3) -> Vec3 {
    Vec3::new(-v.x, v.y, -v.z)
}

fn pane_for_triangle([a, b, c]: [Vec3; 3]) -> Pane {
    let normal = (b - a).cross(c - a).abs();
    let center = (a + b + c) / 3.0;
    if normal.x > normal.z {
        if center.x > 0.0 {
            Pane::Left
        } else {
            Pane::Right
        }
    } else if center.z > 0.0 {
        Pane::Windshield
    } else {
        Pane::Rear
    }
}

fn project_to_glass(point: Vec3, [a, b, c]: [Vec3; 3]) -> Option<Vec3> {
    let ab = b - a;
    let ac = c - a;
    let delta = point - a;
    let det = ab.x * ac.y - ab.y * ac.x;
    if det.abs() < 1.0e-8 {
        return None;
    }
    let u = (delta.x * ac.y - delta.y * ac.x) / det;
    let v = (ab.x * delta.y - ab.y * delta.x) / det;
    if u < -1.0e-4 || v < -1.0e-4 || u + v > 1.0 + 1.0e-4 {
        return None;
    }
    // Seat side of the windshield so the opaque exterior pane never clips the marks.
    Some(a + ab * u + ac * v - Vec3::Z * 0.004)
}

fn windshield_cracks(pieces: &[Piece]) -> Vec<(Vec3, Vec3)> {
    let project = |point| {
        pieces
            .iter()
            .filter_map(|piece| piece.glass.as_ref().map(|glass| (piece, glass)))
            .find_map(|(piece, glass)| {
                piece
                    .indices
                    .chunks_exact(3)
                    .zip(glass)
                    .find_map(|(idx, pane)| {
                        if !matches!(pane, Pane::Windshield) {
                            return None;
                        }
                        let [a, b, c] =
                            [idx[0], idx[1], idx[2]].map(|i| piece.positions[i as usize]);
                        project_to_glass(point, [a, b, c])
                    })
            })
    };
    // Sparse impact spokes in the driver's forward view. Project onto the
    // actual curved glass so they stay on the car during pitching and dents.
    let crack_paths: &[&[(f32, f32)]] = &[
        &[(0.23, 0.65), (0.17, 0.685), (0.11, 0.737), (0.035, 0.776)],
        &[(0.23, 0.65), (0.26, 0.709), (0.246, 0.755), (0.271, 0.79)],
        &[(0.23, 0.65), (0.31, 0.659), (0.383, 0.687), (0.466, 0.695)],
        &[(0.23, 0.65), (0.292, 0.627), (0.33, 0.578), (0.413, 0.55)],
        &[(0.23, 0.65), (0.2, 0.611), (0.207, 0.565), (0.157, 0.54)],
        &[(0.23, 0.65), (0.157, 0.627), (0.105, 0.635), (0.025, 0.602)],
        &[
            (0.157, 0.627),
            (0.17, 0.685),
            (0.26, 0.709),
            (0.31, 0.659),
            (0.292, 0.627),
        ],
    ];
    crack_paths
        .iter()
        .flat_map(|path| path.windows(2))
        .filter_map(|segment| {
            let (ax, ay) = segment[0];
            let (bx, by) = segment[1];
            Some((
                project(Vec3::new(ax, ay, 0.0))?,
                project(Vec3::new(bx, by, 0.0))?,
            ))
        })
        .collect()
}

fn tagged(name: &str) -> Option<Group> {
    let panel = match name {
        "Hood" => Some(PartKind::Hood),
        "Trunk" => Some(PartKind::Trunk),
        "DoorL" => Some(PartKind::DoorLeft),
        "DoorR" => Some(PartKind::DoorRight),
        "BumperF" => Some(PartKind::BumperFront),
        "BumperR" => Some(PartKind::BumperRear),
        _ => None,
    };
    if let Some(part) = panel {
        return Some(Group::Panel(part));
    }
    if name == "FrontAxle" {
        return Some(Group::Link(Assembly::FrontAxle));
    }
    if name == "RearAxle" {
        return Some(Group::Link(Assembly::RearAxle));
    }
    for (i, corner) in ["FL", "FR", "RL", "RR"].into_iter().enumerate() {
        if name.strip_prefix("Wheel") == Some(corner) {
            return Some(Group::Wheel(i as u8));
        }
        if name.strip_prefix("Halfshaft") == Some(corner) {
            return Some(Group::Link(Assembly::Halfshaft(i as u8)));
        }
        if ["Suspension", "Brake", "Knuckle"]
            .iter()
            .any(|p| name.strip_prefix(p) == Some(corner))
        {
            return Some(Group::Link(Assembly::Suspension(i as u8)));
        }
    }
    None
}

impl Model {
    fn read(bytes: &[u8]) -> Option<Self> {
        fn visit(
            node: gltf::Node<'_>,
            parent: Mat4,
            inherited: Group,
            blob: &[u8],
            out: &mut Model,
        ) {
            let name = node.name().unwrap_or("");
            let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            let group = tagged(name).unwrap_or(inherited);
            if let Some(Group::Panel(part)) = tagged(name) {
                out.panel_pivots[part.index()] = convert(transform.transform_point3(Vec3::ZERO));
            }
            if let Some(mesh) = node.mesh() {
                for primitive in mesh.primitives() {
                    if primitive.mode() != gltf::mesh::Mode::Triangles {
                        continue;
                    }
                    let reader = primitive.reader(|buffer| (buffer.index() == 0).then_some(blob));
                    let (Some(pos), Some(nrm), Some(idx)) = (
                        reader.read_positions(),
                        reader.read_normals(),
                        reader.read_indices(),
                    ) else {
                        continue;
                    };
                    let positions: Vec<_> = pos
                        .map(|p| convert(transform.transform_point3(p.into())))
                        .collect();
                    let normals: Vec<_> = nrm
                        .map(|n| {
                            direct(transform.transform_vector3(n.into())).normalize_or(Vec3::Y)
                        })
                        .collect();
                    let indices: Vec<_> = idx.into_u32().collect();
                    if positions.is_empty()
                        || normals.len() != positions.len()
                        || indices.len() % 3 != 0
                        || indices.iter().any(|&i| i as usize >= positions.len())
                    {
                        continue;
                    }
                    let material = primitive.material();
                    let pbr = material.pbr_metallic_roughness();
                    let base = pbr.base_color_factor();
                    // RainGame batches all four fixed panes in one Windows
                    // primitive. Classify faces, retaining their moving group.
                    let glass =
                        (material.alpha_mode() == gltf::material::AlphaMode::Blend).then(|| {
                            indices
                                .chunks_exact(3)
                                .map(|idx| {
                                    pane_for_triangle(
                                        [idx[0], idx[1], idx[2]].map(|i| positions[i as usize]),
                                    )
                                })
                                .collect()
                        });
                    out.pieces.push(Piece {
                        group,
                        glass,
                        positions,
                        normals,
                        indices,
                        color: [base[0], base[1], base[2], pbr.roughness_factor().max(0.21)],
                        metallic: pbr.metallic_factor(),
                    });
                }
            }
            for child in node.children() {
                visit(child, transform, group, blob, out);
            }
        }
        let asset = foreplay_assets::parse_gltf_from_slice_checked(bytes).ok()?;
        let blob = asset.blob.as_deref()?;
        let mut out = Self {
            pieces: Vec::new(),
            panel_pivots: [Vec3::ZERO; 6],
            windshield_cracks: Vec::new(),
        };
        for root in asset.default_scene()?.nodes() {
            visit(root, Mat4::IDENTITY, Group::Body, blob, &mut out);
        }
        out.windshield_cracks = windshield_cracks(&out.pieces);
        (!out.pieces.is_empty()).then_some(out)
    }

    fn group_bounds(&self, group: Group) -> Option<(Vec3, Vec3)> {
        let points = self
            .pieces
            .iter()
            .filter(|p| p.group == group)
            .flat_map(|p| p.positions.iter().copied());
        let (min, max) = points.fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(min, max), v| (min.min(v), max.max(v)),
        );
        min.is_finite().then(|| {
            (
                (max + min) * 0.5,
                ((max - min) * 0.5).max(Vec3::splat(0.025)),
            )
        })
    }

    pub(super) fn bounds(&self, part: Assembly) -> Option<(Vec3, Vec3)> {
        self.group_bounds(Group::Link(part))
    }
    pub(super) fn panel_pivots(&self) -> [Vec3; 6] {
        self.panel_pivots
    }
    pub(super) fn part_boxes(&self, spec: &VehicleSpec) -> [(Vec3, Vec3); 10] {
        PartKind::ALL.map(|p| {
            self.group_bounds(if p.is_wheel() {
                Group::Wheel((p.index() - 6) as u8)
            } else {
                Group::Panel(p)
            })
            .unwrap_or_else(|| mesh::part_box(p, spec))
        })
    }
}

fn matrix(r: [f32; 4], p: [f32; 3]) -> Mat4 {
    Mat4::from_rotation_translation(Quat::from_array(r), p.into())
}
fn hinge(p: PartKind, pivot: Vec3, angle: f32) -> Mat4 {
    let axis = match p {
        PartKind::Hood | PartKind::BumperFront => Vec3::NEG_X,
        PartKind::Trunk | PartKind::BumperRear => Vec3::X,
        PartKind::DoorLeft => Vec3::NEG_Y,
        PartKind::DoorRight => Vec3::Y,
        _ => return Mat4::IDENTITY,
    };
    let q = Quat::from_axis_angle(axis, angle);
    Mat4::from_rotation_translation(q, pivot - q * pivot)
}

pub(in crate::oxide_mst_view) struct Art {
    shape: Option<(u32, u32)>,
    deformed: Vec<Vec<Vec3>>,
    launch_shapes: Vec<(Group, Vec<Vec<Vec3>>)>,
}

impl Default for Art {
    fn default() -> Self {
        Self {
            shape: None,
            deformed: Vec::new(),
            launch_shapes: Vec::new(),
        }
    }
}

impl Art {
    pub(in crate::oxide_mst_view) fn mounted(&self) -> bool {
        saloon().is_some()
    }

    pub(in crate::oxide_mst_view) fn stage(
        &mut self,
        out: &mut Vec<DynColorVertex>,
        car: &View,
        world: &OxideCollisionWorld,
        cockpit: bool,
    ) {
        if let Some((center, half, yaw)) = mrsdaisy_road::obstacle(world) {
            let pose = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), center);
            block(out, pose, half, [0.32, 0.30, 0.25, 0.94]);
            for side in [-1.0, 1.0] {
                let plate =
                    pose * Mat4::from_translation(Vec3::new(0.0, 0.25, side * (half.z + 0.004)));
                block(
                    out,
                    plate,
                    Vec3::new(half.x * 0.91, 0.073, 0.006),
                    [0.065, 0.065, 0.058, 0.73],
                );
                for x in [-0.37, 0.0, 0.37] {
                    let reflector = plate * Mat4::from_translation(Vec3::new(x, 0.0, side * 0.008));
                    block(
                        out,
                        reflector,
                        Vec3::new(0.10, 0.045, 0.004),
                        [0.88, 0.45, 0.105, 0.62],
                    );
                }
            }
        }
        let parameters = spec(car.drift_tune);
        let damage = car.damage();
        let pose = matrix(car.rotation, car.position);
        if let Some(model) = saloon() {
            if self.shape.is_some_and(|(epoch, _)| epoch != car.epoch) {
                self.launch_shapes.clear();
            }
            if self.shape != Some((car.epoch, car.impact)) {
                self.deformed = model
                    .pieces
                    .iter()
                    .map(|part| {
                        part.positions
                            .iter()
                            .map(|&v| {
                                if matches!(part.group, Group::Wheel(_)) {
                                    v
                                } else {
                                    damage.deform(v, &parameters)
                                }
                            })
                            .collect()
                    })
                    .collect();
                self.shape = Some((car.epoch, car.impact));
            }
            for loose in &car.drops {
                let group = loose.assembly.map_or_else(
                    || {
                        let part = PartKind::ALL[loose.id as usize];
                        if part.is_wheel() {
                            Group::Wheel(loose.id - 6)
                        } else {
                            Group::Panel(part)
                        }
                    },
                    Group::Link,
                );
                if !matches!(group, Group::Wheel(_))
                    && !self.launch_shapes.iter().any(|(g, _)| *g == group)
                {
                    let frozen = Damage {
                        zones: loose.zones,
                        ..Damage::default()
                    };
                    self.launch_shapes.push((
                        group,
                        model
                            .pieces
                            .iter()
                            .filter(|p| p.group == group)
                            .map(|p| {
                                p.positions
                                    .iter()
                                    .map(|&v| frozen.deform(v, &parameters))
                                    .collect()
                            })
                            .collect(),
                    ));
                }
            }
            let hubs = mesh::wheel_hubs(&parameters);
            let mut ordinals = Vec::<(Group, usize)>::new();
            for (i, part) in model.pieces.iter().enumerate() {
                let count =
                    if let Some((_, n)) = ordinals.iter_mut().find(|(g, _)| *g == part.group) {
                        *n += 1;
                        *n - 1
                    } else {
                        ordinals.push((part.group, 1));
                        0
                    };
                let loose = car.drops.iter().find(|d| match part.group {
                    Group::Body => false,
                    Group::Panel(p) => d.assembly.is_none() && d.id == p.index() as u8,
                    Group::Wheel(w) => d.assembly.is_none() && d.id == w + 6,
                    Group::Link(a) => d.assembly == Some(a),
                });
                if cockpit && part.glass.is_some() {
                    continue;
                }
                let transform = match (part.group, loose) {
                    (Group::Wheel(w), Some(d)) => {
                        matrix(d.rotation, d.position) * Mat4::from_translation(-hubs[w as usize])
                    }
                    (_, Some(d)) => {
                        matrix(d.rotation, d.position)
                            * Mat4::from_translation(-Vec3::from_array(d.center))
                    }
                    (Group::Wheel(w), None) => {
                        let (hub, steer, spin, attached) = car.wheels[w as usize];
                        if !attached {
                            continue;
                        }
                        Mat4::from_translation(hub.into())
                            * Mat4::from_quat(Quat::from_array(car.rotation))
                            * Mat4::from_rotation_y(-steer)
                            * Mat4::from_rotation_x(spin)
                            * Mat4::from_translation(-hubs[w as usize])
                    }
                    (Group::Panel(p), None) => {
                        if damage.detached(p) {
                            continue;
                        }
                        let pivot = damage.deform(model.panel_pivots[p.index()], &parameters);
                        pose * hinge(p, pivot, car.hinges[p.index()])
                    }
                    _ => pose,
                };
                let points = if loose.is_some() {
                    self.launch_shapes
                        .iter()
                        .find(|(g, _)| *g == part.group)
                        .and_then(|(_, v)| v.get(count))
                        .unwrap_or(&self.deformed[i])
                } else {
                    &self.deformed[i]
                };
                for (triangle, indices) in part.indices.chunks_exact(3).enumerate() {
                    let glass = part
                        .glass
                        .as_ref()
                        .map(|panes| car.glass[panes[triangle] as usize]);
                    if glass == Some(2) {
                        continue;
                    }
                    let color = if glass == Some(1) {
                        [0.25, 0.36, 0.42, 0.50]
                    } else {
                        part.color
                    };
                    for &idx in indices {
                        let j = idx as usize;
                        out.push(vertex(
                            transform,
                            points[j],
                            part.normals[j],
                            color,
                            part.metallic,
                        ));
                    }
                }
            }
            if cockpit && car.glass[Pane::Windshield as usize] == 1 {
                for &(start, end) in &model.windshield_cracks {
                    let a = damage.deform(start, &parameters);
                    let b = damage.deform(end, &parameters);
                    let width = (b - a).cross(Vec3::Z).normalize_or(Vec3::X) * 0.0007;
                    for point in [
                        a - width,
                        b + width,
                        a + width,
                        a - width,
                        b - width,
                        b + width,
                    ] {
                        out.push(vertex(
                            pose,
                            point,
                            Vec3::NEG_Z,
                            [0.47, 0.57, 0.61, 0.43],
                            0.0,
                        ));
                    }
                }
            }
            return;
        }
        for (id, material, color, mesh) in mesh::build_parts(&parameters, &damage) {
            if cockpit && matches!(id, PartId::Glass(_)) {
                continue;
            }
            let transform = if let PartId::Panel(p) = id {
                pose * hinge(p, mesh::part_box(p, &parameters).0, car.hinges[p.index()])
            } else {
                pose
            };
            emit_mesh(out, &mesh, transform, color, material);
        }
        let (tyre, rim) = mesh::wheel_meshes(&parameters);
        for (i, (hub, steer, spin, attached)) in car.wheels.into_iter().enumerate() {
            let drop = car
                .drops
                .iter()
                .find(|d| d.assembly.is_none() && d.id as usize == i + 6);
            if !attached && drop.is_none() {
                continue;
            }
            let transform = drop.map_or_else(
                || {
                    Mat4::from_translation(hub.into())
                        * Mat4::from_quat(Quat::from_array(car.rotation))
                        * Mat4::from_rotation_y(-steer)
                        * Mat4::from_rotation_x(spin)
                },
                |d| matrix(d.rotation, d.position),
            );
            emit_mesh(
                out,
                &tyre,
                transform,
                [0.035, 0.035, 0.040, 1.0],
                RenderMaterial::Rubber,
            );
            emit_mesh(out, &rim, transform, parameters.rim, RenderMaterial::Chrome);
        }
        for d in &car.drops {
            let transform = matrix(d.rotation, d.position);
            if d.assembly.is_some() {
                block(
                    out,
                    transform,
                    Vec3::new(0.11, 0.12, 0.20),
                    [0.06, 0.06, 0.07, 0.67],
                );
            } else if d.id < 6 {
                let p = PartKind::ALL[d.id as usize];
                let base = Damage {
                    zones: d.zones,
                    ..Default::default()
                };
                for (id, mat, col, part) in mesh::build_parts(&parameters, &base) {
                    if id == PartId::Panel(p) {
                        emit_mesh(
                            out,
                            &part,
                            transform * Mat4::from_translation(-Vec3::from_array(d.center)),
                            col,
                            mat,
                        );
                    }
                }
            }
        }
    }
}

fn vertex(matrix: Mat4, p: Vec3, n: Vec3, color: [f32; 4], metal: f32) -> DynColorVertex {
    let normal = (matrix * Vec4::new(n.x, n.y, n.z, 0.))
        .truncate()
        .normalize_or(Vec3::Y);
    DynColorVertex {
        pos: matrix.transform_point3(p).to_array(),
        normal: normal.to_array(),
        uv: [0.; 2],
        color_rough: color,
        metal_emissive: [metal, 0., 0., 0.],
    }
}
fn emit_mesh(
    out: &mut Vec<DynColorVertex>,
    mesh: &mesh::PartMesh,
    pose: Mat4,
    mut color: [f32; 4],
    mat: RenderMaterial,
) {
    color[3] = if mat == RenderMaterial::Rubber {
        0.82
    } else {
        0.36
    };
    let metal = if mat == RenderMaterial::Chrome {
        0.7
    } else {
        0.08
    };
    for &id in &mesh.indices {
        let i = id as usize;
        out.push(vertex(
            pose,
            mesh.positions[i].into(),
            mesh.normals[i].into(),
            color,
            metal,
        ));
    }
}
fn block(out: &mut Vec<DynColorVertex>, pose: Mat4, half: Vec3, color: [f32; 4]) {
    for (n, a, b) in [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y, Vec3::X),
    ] {
        for (x, y) in [
            (-1., -1.),
            (1., -1.),
            (1., 1.),
            (-1., -1.),
            (1., 1.),
            (-1., 1.),
        ] {
            out.push(vertex(pose, (n + a * x + b * y) * half, n, color, 0.));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrsdaisy_faces_identify_glass_by_orientation_and_side() {
        let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
        assert!(matches!(
            pane_for_triangle(face.map(|p| p + Vec3::Z)),
            Pane::Windshield
        ));
        assert!(matches!(
            pane_for_triangle(face.map(|p| p - Vec3::Z)),
            Pane::Rear
        ));
        let flank = [Vec3::ZERO, Vec3::Y, Vec3::Z];
        assert!(matches!(
            pane_for_triangle(flank.map(|p| p + Vec3::X)),
            Pane::Left
        ));
        assert!(matches!(
            pane_for_triangle(flank.map(|p| p - Vec3::X)),
            Pane::Right
        ));
    }

    #[test]
    fn mrsdaisy_mounted_601_panes_axles_and_pivots() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/mrsdaisy/rain-601-assemblies.glb");
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("local RainGame 601 asset unavailable");
                return;
            }
            Err(err) => panic!("read 601 assembly GLB: {err}"),
        };
        let model = Model::read(&bytes).expect("read 601 assembly GLB");
        assert_eq!(model.pieces.len(), 101);
        let mut panes = [0; 4];
        for pane in model
            .pieces
            .iter()
            .filter_map(|p| p.glass.as_ref())
            .flatten()
        {
            panes[*pane as usize] += 1;
        }
        assert_eq!(panes, [172, 138, 290, 290]);
        assert_eq!(model.windshield_cracks.len(), 22);
        assert!(
            model
                .pieces
                .iter()
                .any(|p| p.group == Group::Link(Assembly::FrontAxle))
        );
        assert!(
            model
                .pieces
                .iter()
                .any(|p| p.group == Group::Link(Assembly::RearAxle))
        );
        for i in 0..4 {
            assert_eq!(
                model
                    .pieces
                    .iter()
                    .filter(|p| p.group == Group::Wheel(i))
                    .count(),
                4
            );
            assert_eq!(
                model
                    .pieces
                    .iter()
                    .filter(|p| p.group == Group::Link(Assembly::Suspension(i)))
                    .count(),
                6
            );
            assert_eq!(model.bounds(Assembly::Halfshaft(i)).is_some(), i < 2);
        }
        let pivots = model.panel_pivots();
        let front_pivot = pivots[PartKind::BumperFront.index()];
        let rear_pivot = pivots[PartKind::BumperRear.index()];
        assert!((front_pivot.z - 1.762).abs() < 1.0e-5);
        assert!((rear_pivot.z + 1.716).abs() < 1.0e-5);
        for part in [PartKind::Hood, PartKind::Trunk] {
            let resting_center = model.group_bounds(Group::Panel(part)).unwrap().0;
            let open = hinge(part, pivots[part.index()], 0.6);
            assert!(open.transform_point3(resting_center).y > resting_center.y + 0.05);
        }
    }
}
