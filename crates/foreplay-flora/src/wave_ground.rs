// SPDX-License-Identifier: MPL-2.0
//! Wave A ground fixtures. Seeded anatomy remains attached to the same land or water anchor
//! throughout its continuous pose and the three geometric LODs.

use std::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec3};

use crate::{
    grass::{GrassLod, GrassPose, GrassShape, blue_grama_mesh},
    grow::carry_normal,
    plant_lod::PlantSurfaceVertex,
    rng::Rng,
};

const STEPS: usize = 24;
const GOLDEN_ANGLE: f32 = 2.399_963_1;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum WaveGroundSpecies {
    BlueGrama,
    ResurrectionFern,
    Eelgrass,
}

impl WaveGroundSpecies {
    pub const ALL: [Self; 3] = [Self::BlueGrama, Self::ResurrectionFern, Self::Eelgrass];

    pub const fn name(self) -> &'static str {
        match self {
            Self::BlueGrama => "Blue grama",
            Self::ResurrectionFern => "Resurrection fern",
            Self::Eelgrass => "Common eelgrass",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::BlueGrama => "blue-grama",
            Self::ResurrectionFern => "resurrection-fern",
            Self::Eelgrass => "eelgrass",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WaveGroundLod {
    Near,
    Middle,
    Far,
}

impl WaveGroundLod {
    const fn stride(self) -> usize {
        match self {
            Self::Near => 2,
            Self::Middle => 4,
            Self::Far => 8,
        }
    }

    const fn cross_section(self) -> &'static [f32] {
        match self {
            Self::Near => &[-1.0, -0.67, -0.34, 0.0, 0.34, 0.67, 1.0],
            Self::Middle | Self::Far => &[-1.0, 0.0, 1.0],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WaveGroundPose {
    /// Surface anchor in world-space metres.
    pub origin_m: Vec3,
    /// Outward normal of the ground, rock face, bark or seabed.
    pub surface_normal: Vec3,
    pub time_s: f32,
    pub wind_mps: Vec3,
    /// World-space water current. Eelgrass uses this field independently of wind.
    pub flow_mps: Vec3,
    /// Hydration fraction (0 dry, 1 hydrated). This does not move the anchors.
    pub hydration: f32,
    /// Blue grama's culm growth (0 vegetative, 1 mature).
    pub maturity: f32,
}

impl Default for WaveGroundPose {
    fn default() -> Self {
        Self {
            origin_m: Vec3::ZERO,
            surface_normal: Vec3::Y,
            time_s: 0.0,
            wind_mps: Vec3::ZERO,
            flow_mps: Vec3::ZERO,
            hydration: 1.0,
            maturity: 1.0,
        }
    }
}

#[derive(Default, Debug)]
pub struct WaveGroundMesh {
    pub vertices: Vec<PlantSurfaceVertex>,
    pub indices: Vec<u32>,
    /// One stable local organ ID per vertex. IDs are nested across LODs.
    pub organ_ids: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct WaveGroundPatch {
    species: WaveGroundSpecies,
    seed: u64,
}

impl WaveGroundPatch {
    pub const fn grow(species: WaveGroundSpecies, seed: u64) -> Self {
        Self { species, seed }
    }

    pub fn mesh(self, lod: WaveGroundLod, pose: WaveGroundPose) -> WaveGroundMesh {
        self.mesh_shaped(lod, pose, GrassShape::default())
    }

    /// The same with blue grama's tuft fuller, longer or limper. Its two neighbours ignore it.
    pub fn mesh_shaped(
        self,
        lod: WaveGroundLod,
        pose: WaveGroundPose,
        shape: GrassShape,
    ) -> WaveGroundMesh {
        let mut pose = pose;
        pose.origin_m = finite_vector(pose.origin_m);
        pose.surface_normal = finite_vector(pose.surface_normal).normalize_or(Vec3::Y);
        pose.wind_mps = finite_vector(pose.wind_mps).clamp_length_max(34.0);
        pose.flow_mps = finite_vector(pose.flow_mps).clamp_length_max(4.0);
        pose.time_s = if pose.time_s.is_finite() {
            pose.time_s
        } else {
            0.0
        };
        pose.hydration = unit_interval(pose.hydration);
        pose.maturity = unit_interval(pose.maturity);
        let orientation = Quat::from_rotation_arc(Vec3::Y, pose.surface_normal);
        let to_local = orientation.inverse();
        let local_wind = to_local * pose.wind_mps;
        let local_flow = to_local * pose.flow_mps;
        let local_origin = to_local * pose.origin_m;
        let mut rng = Rng::new(self.seed);
        let mut mesh = match self.species {
            WaveGroundSpecies::BlueGrama => {
                let grass = blue_grama_mesh(
                    self.seed,
                    match lod {
                        WaveGroundLod::Near => GrassLod::Near,
                        WaveGroundLod::Middle => GrassLod::Middle,
                        WaveGroundLod::Far => GrassLod::Far,
                    },
                    GrassPose {
                        origin_m: local_origin,
                        wind_mps: local_wind,
                        time_s: pose.time_s,
                        senescence: 1.0 - pose.hydration,
                        ..GrassPose::default()
                    },
                    pose.maturity,
                    shape,
                );
                let mut organ_ids = Vec::with_capacity(grass.vertices.len());
                let vertices = grass
                    .vertices
                    .into_iter()
                    .map(|v| {
                        organ_ids.push(v.blade_id);
                        PlantSurfaceVertex {
                            position: (Vec3::from(v.position) - local_origin).to_array(),
                            normal: v.normal,
                            color: v.color,
                            transmission: v.translucency,
                        }
                    })
                    .collect();
                WaveGroundMesh {
                    vertices,
                    indices: grass.indices,
                    organ_ids,
                }
            }
            WaveGroundSpecies::ResurrectionFern => {
                fern(&mut rng, lod, pose, local_wind, local_origin)
            }
            WaveGroundSpecies::Eelgrass => {
                eelgrass(&mut rng, lod, pose.time_s, local_flow, local_origin)
            }
        };
        for v in &mut mesh.vertices {
            v.position = (pose.origin_m + orientation * Vec3::from(v.position)).to_array();
            v.normal = (orientation * Vec3::from(v.normal)).to_array();
        }
        mesh
    }
}

fn finite_vector(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

fn unit_interval(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

#[derive(Clone, Copy)]
struct Frame {
    center: Vec3,
    tangent: Vec3,
    side: Vec3,
}

impl Frame {
    fn normal(self) -> Vec3 {
        self.side.cross(self.tangent)
    }
}

fn cord(
    root: Vec3,
    length_m: f32,
    side: Vec3,
    tangent: impl Fn(f32) -> Vec3,
) -> [Frame; STEPS + 1] {
    let start = tangent(0.0);
    let mut frames = [Frame {
        center: root,
        tangent: start,
        side,
    }; STEPS + 1];
    let ds = length_m / STEPS as f32;
    for i in 1..=STEPS {
        let before = frames[i - 1];
        let tangent_now = tangent(i as f32 / STEPS as f32);
        frames[i] = Frame {
            center: before.center + tangent((i as f32 - 0.5) / STEPS as f32) * ds,
            tangent: tangent_now,
            side: carry_normal(before.tangent, tangent_now, before.side),
        };
    }
    frames
}

fn horizontal(angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    Vec3::new(c, 0.0, s)
}

fn tangent_plane(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

impl WaveGroundMesh {
    fn vertex(&mut self, id: u32, position: Vec3, normal: Vec3, color: Vec3, transmission: f32) {
        self.vertices.push(PlantSurfaceVertex {
            position: position.to_array(),
            normal: normal.to_array(),
            color: color.to_array(),
            transmission,
        });
        self.organ_ids.push(id);
    }

    fn strip_row(&mut self, columns: u32) {
        let upper = self.vertices.len() as u32 - columns;
        for i in 0..columns - 1 {
            let a = upper - columns + i;
            let b = upper + i;
            self.indices.extend([a, a + 1, b, a + 1, b + 1, b]);
        }
    }

    fn strip_tip(&mut self, columns: u32) {
        let tip = self.vertices.len() as u32 - 1;
        for i in 0..columns - 1 {
            let a = tip - columns + i;
            self.indices.extend([a, a + 1, tip]);
        }
    }

    fn tube(
        &mut self,
        id: u32,
        frames: &[Frame; STEPS + 1],
        stride: usize,
        stem: impl Fn(f32) -> (f32, Vec3),
    ) {
        for i in (0..=STEPS).step_by(stride) {
            let frame = frames[i];
            let (radius, color) = stem(i as f32 / STEPS as f32);
            let forward = frame.tangent.cross(frame.side);
            for radial in [frame.side, forward, -frame.side, -forward] {
                self.vertex(id, frame.center + radial * radius, radial, color, 0.13);
            }
            if i > 0 {
                let upper = self.vertices.len() as u32 - 4;
                for side in 0..4 {
                    let a = upper - 4 + side;
                    let b = upper - 4 + (side + 1) % 4;
                    self.indices.extend([a, b, a + 4, b, b + 4, a + 4]);
                }
            }
        }
    }
}

fn eelgrass(
    rng: &mut Rng,
    lod: WaveGroundLod,
    time_s: f32,
    flow: Vec3,
    position: Vec3,
) -> WaveGroundMesh {
    let mut mesh = WaveGroundMesh::default();
    let count = match lod {
        WaveGroundLod::Near => 14,
        WaveGroundLod::Middle => 8,
        WaveGroundLod::Far => 4,
    };
    let rotation = rng.range(0.0, TAU);
    let current = tangent_plane(flow);
    let velocity = current.length();
    let axial = current.normalize_or_zero();
    let drag = 3.2 * velocity * velocity / (0.32 + velocity * velocity);
    let phase = time_s * 3.2 - position.dot(axial) * 2.3;
    let cross_section = lod.cross_section();
    let columns = cross_section.len() as u32;
    for id in 0..count as u32 {
        let rank = id / 3;
        let shoot = id % 3;
        let heading = horizontal(rotation + id as f32 * GOLDEN_ANGLE + rng.range(-0.52, 0.52));
        let fan = horizontal(rotation + shoot as f32 * TAU / 3.0);
        let root = fan * (0.022 + shoot as f32 * 0.010) + heading * rank as f32 * 0.0014;
        let length = rng.range(0.24, 0.54);
        let width = rng.range(0.0048, 0.0091);
        let twist = rng.range(-0.25, 0.25);
        let part_phase = rng.range(0.0, TAU);
        let shade = rng.range(0.82, 1.19);
        let side = heading.cross(Vec3::Y);
        let arch = rng.range(0.53, 1.10);
        let members = cord(root, length, side, |t| {
            let (s, c) = (0.13 + arch * t.powf(1.7)).sin_cos();
            let rest = Vec3::Y * c + heading * s;
            let swell = 0.91 + 0.09 * (phase + t * 2.4).sin();
            let bend = axial * (drag * swell)
                + side * (drag * 0.10 * (phase * 2.3 + part_phase + t * 2.0).sin());
            (rest + bend * t * (0.33 + t * 0.67)).normalize_or(rest)
        });
        for step in (0..=STEPS).step_by(lod.stride()) {
            let t = step as f32 / STEPS as f32;
            let frame = members[step];
            let cross = Quat::from_axis_angle(frame.tangent, twist * t) * frame.side;
            let normal = cross.cross(frame.tangent);
            let base_color = Vec3::new(0.095, 0.171, 0.035) * shade;
            let root_color = Vec3::new(0.165, 0.182, 0.062) * shade;
            let color = root_color.lerp(base_color, (t * 5.0).min(1.0));
            let width_factor = (0.58 + 0.42 * (t * 8.0).min(1.0)) * (1.0 - 0.12 * t * t);
            let radius = 0.5 * width * width_factor;
            for &u in cross_section {
                let curl = 0.16 * u * u;
                let n = (cross + normal * (0.32 * u))
                    .cross(frame.tangent)
                    .normalize();
                let vein = 1.0 + 0.11 * (u * PI * 3.0).cos().powi(8);
                // The terminal rim spans the full ribbon with its margins behind the middle.
                let nose = if step == STEPS {
                    frame.tangent * (1.32 * u * u)
                } else {
                    Vec3::ZERO
                };
                mesh.vertex(
                    id,
                    frame.center + radius * (cross * u + normal * curl - nose),
                    n,
                    color * vein,
                    0.44 + 0.12 * t,
                );
            }
            if step > 0 {
                mesh.strip_row(columns);
            }
        }
    }
    mesh
}

fn fern(
    rng: &mut Rng,
    lod: WaveGroundLod,
    pose: WaveGroundPose,
    wind: Vec3,
    world_anchor: Vec3,
) -> WaveGroundMesh {
    let mut mesh = WaveGroundMesh::default();
    let count = match lod {
        WaveGroundLod::Near => 8,
        WaveGroundLod::Middle => 6,
        WaveGroundLod::Far => 4,
    };
    let pinna_stride = lod.stride() / 2;
    let surface_wind = tangent_plane(wind);
    let direction = surface_wind.normalize_or_zero();
    let pressure = (surface_wind.length() / 11.0).min(1.0);
    let field = pose.time_s * 3.2 - world_anchor.dot(direction) * 4.0;
    let dry = 1.0 - pose.hydration;
    let rotation = rng.range(0.0, TAU);
    let runner_direction = horizontal(rotation);
    let runner_side = runner_direction.cross(Vec3::Y);
    let runner = cord(
        Vec3::Y * 0.003 - runner_direction * 0.079,
        0.153,
        runner_side,
        |t| (runner_direction + runner_side * (0.26 * (t * TAU).sin())).normalize(),
    );
    let bark = Vec3::new(0.080, 0.045, 0.018);
    mesh.tube(0, &runner, lod.stride(), |t| (0.0021 - 0.0008 * t, bark));
    for shoot in 0..count {
        let id = (shoot as u32 + 1) << 8;
        let on_runner = (shoot * 13 + 3) % 22;
        let root = runner[on_runner].center;
        let direction = horizontal(rotation + shoot as f32 * GOLDEN_ANGLE + rng.range(-0.26, 0.26));
        let side = direction.cross(Vec3::Y);
        let length = rng.range(0.121, 0.205);
        let scale = rng.range(0.82, 1.18);
        let elevation = rng.range(0.42, 0.82);
        let flutter = rng.range(0.0, TAU);
        let live = Vec3::new(0.101, 0.244, 0.029) * scale;
        let dormant = Vec3::new(0.168, 0.087, 0.021) * scale;
        let color = live.lerp(dormant, dry.powf(0.8));
        let frond = cord(root, length, side, |t| {
            // Hydration relaxes curvature over the entire rachis; the stipe stays on the bark.
            let roll = (4.18 * dry - 0.95) * t.powf(1.42);
            let (s, c) = (elevation + roll).sin_cos();
            let rest = direction * c + Vec3::Y * s;
            let gust = 0.73 + 0.27 * (field + flutter * 0.17).sin();
            (rest + surface_wind * (0.029 * gust * t * t * (1.0 - 0.52 * dry))).normalize_or(rest)
        });
        mesh.tube(id, &frond, lod.stride(), |t| {
            (0.00110 - 0.00083 * t, bark.lerp(color, t))
        });
        for rank in (0..13).step_by(pinna_stride) {
            for k in 0..2 {
                let side_sign = k as f32 * 2.0 - 1.0;
                let sample = 7 + rank;
                let parent = frond[sample];
                let u = (rank + 1) as f32 / 14.0;
                let branch =
                    (parent.side * side_sign + parent.tangent * (0.15 + u * 0.50)).normalize();
                let anchor = parent.center + parent.tangent * (side_sign * 0.00085);
                let lamina = (0.010 + 0.021 * (PI * u.powf(0.53)).sin()) * scale;
                let spin = pressure * (field * 3.1 + flutter + rank as f32 * 0.39).sin() * 0.18;
                pinna(
                    &mut mesh,
                    id + 1 + rank as u32 * 2 + k as u32,
                    anchor,
                    branch,
                    parent.normal(),
                    lamina,
                    color,
                    dry,
                    spin,
                    lod,
                );
            }
        }
        let last = frond[21];
        pinna(
            &mut mesh,
            id + 64,
            last.center,
            last.tangent,
            last.normal(),
            length * 0.159,
            color * 0.91,
            dry * 0.28,
            0.0,
            lod,
        );
    }
    mesh
}

#[allow(clippy::too_many_arguments)]
fn pinna(
    mesh: &mut WaveGroundMesh,
    id: u32,
    root: Vec3,
    extension: Vec3,
    dorsal: Vec3,
    length: f32,
    base_color: Vec3,
    dry: f32,
    spin: f32,
    lod: WaveGroundLod,
) {
    let side = extension.cross(dorsal).normalize();
    let leaf = cord(root, length, side, |t| {
        let curl = (0.12 + (1.12 * dry + spin) * t) * t + 1.07 * dry * t * t;
        let (s, c) = curl.sin_cos();
        extension * c + dorsal * s
    });
    let cross = if lod == WaveGroundLod::Near {
        &[-1.0, -0.52, 0.0, 0.52, 1.0][..]
    } else {
        &[-1.0, 0.0, 1.0]
    };
    let columns = cross.len() as u32;
    for step in (0..=STEPS).step_by((lod.stride() * 2).min(8)) {
        let t = step as f32 / STEPS as f32;
        let frame = leaf[step];
        let normal = frame.normal();
        let transmission = 0.59 - dry * 0.32;
        if step == STEPS {
            mesh.vertex(id, frame.center, normal, base_color * 0.89, transmission);
            mesh.strip_tip(columns);
            continue;
        }
        let width = length * (0.068 + 0.12 * (PI * t).sin().powf(0.55));
        let cup = 0.21 + 0.34 * dry;
        for &u in cross {
            let rib = 1.0 + 0.16 * (1.0_f32 - f32::abs(u)).powi(5);
            let edge = 1.0 - (0.07 + 0.13 * dry) * f32::abs(u).powi(3);
            let scales = 0.94 + 0.06 * (step as f32 * 1.89 + id as f32 * 2.13 + u * 15.0).cos();
            let profile = frame.side * u + normal * (cup * u * u);
            let n = (frame.side + normal * (2.0 * cup * u))
                .cross(frame.tangent)
                .normalize();
            mesh.vertex(
                id,
                frame.center + profile * width,
                n,
                base_color * rib * edge * scales,
                transmission,
            );
        }
        if step > 0 {
            mesh.strip_row(columns);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn positions(mesh: &WaveGroundMesh, id: u32) -> Vec<Vec3> {
        mesh.organ_ids
            .iter()
            .zip(&mesh.vertices)
            .filter(|(organ, _)| **organ == id)
            .map(|(_, v)| Vec3::from(v.position))
            .collect()
    }

    #[test]
    fn geometry_is_deterministic_with_nested_ids_and_outward_winding() {
        for species in WaveGroundSpecies::ALL {
            let patch = WaveGroundPatch::grow(species, 52);
            let pose = WaveGroundPose {
                wind_mps: Vec3::X * 4.0,
                flow_mps: Vec3::X * 0.7,
                surface_normal: Vec3::new(0.3, 0.85, 0.3),
                time_s: 1.14,
                ..WaveGroundPose::default()
            };
            let near = patch.mesh(WaveGroundLod::Near, pose);
            let middle = patch.mesh(WaveGroundLod::Middle, pose);
            let far = patch.mesh(WaveGroundLod::Far, pose);
            let repeated = patch.mesh(WaveGroundLod::Near, pose);
            assert_eq!(near.indices, repeated.indices);
            assert_eq!(near.organ_ids, repeated.organ_ids);
            assert!(
                near.vertices
                    .iter()
                    .zip(repeated.vertices)
                    .all(|(a, b)| a.position == b.position && a.normal == b.normal)
            );
            assert!(
                near.indices.len() > middle.indices.len()
                    && middle.indices.len() > far.indices.len()
            );
            let ids =
                |mesh: &WaveGroundMesh| mesh.organ_ids.iter().copied().collect::<BTreeSet<_>>();
            assert!(ids(&far).is_subset(&ids(&middle)) && ids(&middle).is_subset(&ids(&near)));
            for mesh in [near, middle, far] {
                assert_eq!(mesh.vertices.len(), mesh.organ_ids.len());
                assert_eq!(mesh.indices.len() % 3, 0);
                for [a, b, c] in mesh.indices.as_chunks::<3>().0.iter().copied() {
                    let [a, b, c] = [a as usize, b as usize, c as usize];
                    assert_eq!(mesh.organ_ids[a], mesh.organ_ids[b]);
                    assert_eq!(mesh.organ_ids[a], mesh.organ_ids[c]);
                    let [a, b, c] = [mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]];
                    let face = (Vec3::from(b.position) - Vec3::from(a.position))
                        .cross(Vec3::from(c.position) - Vec3::from(a.position));
                    let normal = Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal);
                    assert!(
                        face.dot(normal) > 0.0,
                        "{species:?}, {a:?} {b:?} {c:?}, {face:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn grama_heads_extend_above_basal_leaves_and_move_in_wind() {
        let patch = WaveGroundPatch::grow(WaveGroundSpecies::BlueGrama, 20);
        let still = WaveGroundPose::default();
        let bare = patch.mesh(
            WaveGroundLod::Near,
            WaveGroundPose {
                maturity: 0.0,
                ..still
            },
        );
        let mature = patch.mesh(WaveGroundLod::Near, still);
        let windy = patch.mesh(
            WaveGroundLod::Near,
            WaveGroundPose {
                wind_mps: Vec3::X * 9.0,
                ..still
            },
        );
        let upper_y = |mesh: &WaveGroundMesh| {
            mesh.vertices
                .iter()
                .map(|v| v.position[1])
                .fold(0.0_f32, f32::max)
        };
        assert!(upper_y(&mature) - upper_y(&bare) > 0.18);
        assert_eq!(positions(&mature, 0)[..5], positions(&windy, 0)[..5]);
        let first_head = positions(&mature, 17);
        let windy_head = positions(&windy, 17);
        assert!(
            first_head
                .last()
                .unwrap()
                .distance(*windy_head.last().unwrap())
                > 0.01
        );
        let mid_poses = patch.mesh(WaveGroundLod::Middle, still);
        assert!(upper_y(&mid_poses) > 0.30);
    }

    #[test]
    fn fern_hydration_curls_without_moving_contact_or_changing_topology() {
        let patch = WaveGroundPatch::grow(WaveGroundSpecies::ResurrectionFern, 73);
        let pose = WaveGroundPose {
            origin_m: Vec3::new(2.0, 1.0, -0.5),
            surface_normal: Vec3::X,
            ..WaveGroundPose::default()
        };
        let wet = patch.mesh(WaveGroundLod::Near, pose);
        let dry = patch.mesh(
            WaveGroundLod::Near,
            WaveGroundPose {
                hydration: 0.0,
                ..pose
            },
        );
        assert_eq!(wet.organ_ids, dry.organ_ids);
        assert_eq!(wet.indices, dry.indices);
        assert_eq!(positions(&wet, 0), positions(&dry, 0));
        let wet_rachis = positions(&wet, 256);
        let dry_rachis = positions(&dry, 256);
        assert_eq!(wet_rachis[..4], dry_rachis[..4]);
        assert!(
            wet_rachis
                .last()
                .unwrap()
                .distance(*dry_rachis.last().unwrap())
                > 0.055
        );
        assert!(
            wet.vertices
                .iter()
                .zip(dry.vertices)
                .any(|(a, b)| a.color[1] > b.color[1] + 0.08)
        );
    }

    #[test]
    fn submerged_leaves_reverse_with_flow_and_keep_their_bed_anchors() {
        let patch = WaveGroundPatch::grow(WaveGroundSpecies::Eelgrass, 7);
        let right = patch.mesh(
            WaveGroundLod::Near,
            WaveGroundPose {
                flow_mps: Vec3::X,
                ..WaveGroundPose::default()
            },
        );
        let left = patch.mesh(
            WaveGroundLod::Near,
            WaveGroundPose {
                flow_mps: -Vec3::X,
                ..WaveGroundPose::default()
            },
        );
        let still = patch.mesh(WaveGroundLod::Near, WaveGroundPose::default());
        let wind = patch.mesh(
            WaveGroundLod::Near,
            WaveGroundPose {
                wind_mps: Vec3::X * 20.0,
                ..WaveGroundPose::default()
            },
        );
        for id in 0..14 {
            let r = positions(&right, id);
            let l = positions(&left, id);
            let calm = positions(&still, id);
            assert_eq!(r[..7], l[..7]);
            assert_eq!(r[..7], calm[..7]);
            assert_eq!(calm, positions(&wind, id));
            assert!(r.last().unwrap().x - r[3].x > 0.02, "{id}");
            assert!(l.last().unwrap().x - l[3].x < -0.02, "{id}");
            let length = |surface: &[Vec3]| {
                surface[3..]
                    .iter()
                    .step_by(7)
                    .zip(surface[3..].iter().step_by(7).skip(1))
                    .map(|(a, b)| a.distance(*b))
                    .sum::<f32>()
            };
            assert!((length(&r) - length(&l)).abs() < 0.006);
        }
    }
}
