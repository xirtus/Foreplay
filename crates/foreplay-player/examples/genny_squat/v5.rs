// SPDX-License-Identifier: MPL-2.0
//! Data-only adapter for Genny V5's public GLB and GSLY export formats.
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_anatomy::rigged::BodyLandmarks;
use foreplay_assets::glb::load_glb_or_gltf_bytes;
use foreplay_people::FaceMuscles;
use serde::Deserialize;
use std::path::Path;

use super::{
    draw::{Mesh, Vertex},
    seat::{self, ContactMetrics, Seat},
};

const NAMES: [&str; 21] = [
    "Pelvis",
    "Lumbar",
    "Thoracic",
    "Neck",
    "Head",
    "ClavicleL",
    "UpperArmL",
    "ForearmL",
    "HandL",
    "ClavicleR",
    "UpperArmR",
    "ForearmR",
    "HandR",
    "ThighL",
    "ShinL",
    "FootL",
    "ThighR",
    "ShinR",
    "FootR",
    "BreastL",
    "BreastR",
];
const FEET: [usize; 2] = [15, 18];

struct Surface {
    at: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
    colors: Vec<[f32; 3]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    morphs: Vec<(Option<usize>, f32, Vec<[f32; 3]>)>,
    indices: Vec<u32>,
}
impl Surface {
    fn check(&self) -> Result<(), String> {
        let n = self.at.len();
        if n == 0
            || self.normal.len() != n
            || self.colors.len() != n
            || self.joints.len() != n
            || self.weights.len() != n
            || !self.indices.len().is_multiple_of(3)
            || self.indices.iter().any(|&i| i as usize >= n)
            || self
                .joints
                .iter()
                .flatten()
                .any(|&i| i as usize >= NAMES.len())
            || self.morphs.iter().any(|(_, _, frame)| frame.len() != n)
            || self.at.iter().flatten().any(|x| !x.is_finite())
            || self.normal.iter().flatten().any(|x| !x.is_finite())
            || self.colors.iter().flatten().any(|x| !x.is_finite())
            || self.weights.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("V5 surface contains invalid counts or skinning data".into());
        }
        Ok(())
    }

    fn vertices<'a>(
        &'a self,
        mats: &'a [Mat4; 21],
        face: &'a FaceMuscles,
        correction: &'a [[f32; 3]],
        layer: f32,
    ) -> impl Iterator<Item = Vertex> + 'a {
        let average = |v: [f32; 2]| 0.5 * (v[0] + v[1]);
        // The V5 bundle exposes expression morphs rather than a continuous
        // FACS rig. Map the compatible starter channels onto them.
        let channels = [
            average(face.zygomaticus_major),
            face.blink[0],
            average(face.levator_palpebrae),
            average(face.corrugator),
            average(face.depressor_anguli_oris),
            face.jaw_open,
        ];
        (0..self.at.len()).map(move |i| {
            let mut p = Vec3::from_array(self.at[i]);
            for (channel, weight, delta) in &self.morphs {
                let mix = channel.map_or(0.0, |channel| channels[channel] * weight);
                p += Vec3::from_array(delta[i]) * mix;
            }
            let n = Vec3::from_array(self.normal[i]);
            let mut out = Vec3::ZERO;
            let mut outward = Vec3::ZERO;
            for (id, weight) in self.joints[i].into_iter().zip(self.weights[i]) {
                let world = mats[usize::from(id)];
                out += world.transform_point3(p) * weight;
                outward += world.transform_vector3(n) * weight;
            }
            if let Some(d) = correction.get(i) {
                out += Vec3::from_array(*d);
            }
            Vertex::surface_layer(
                out.to_array(),
                self.colors[i],
                outward.normalize_or_zero().to_array(),
                layer,
            )
        })
    }

    fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + '_ {
        self.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]])
    }
}

#[derive(Deserialize)]
struct Layer {
    pos: [usize; 2],
    nrm: [usize; 2],
    col: [usize; 2],
    si: [usize; 2],
    sw: [usize; 2],
    idx: [usize; 2],
}
#[derive(Deserialize)]
struct Layers {
    skeleton: Layer,
    muscles: Layer,
}
fn get(data: &[u8], [offset, size]: [usize; 2]) -> Result<&[u8], String> {
    let end = offset.checked_add(size).ok_or("invalid V5 buffer range")?;
    data.get(offset..end)
        .ok_or_else(|| "truncated V5 buffer".into())
}
fn number(data: &[u8], offset: usize) -> Result<usize, String> {
    Ok(u32::from_le_bytes(get(data, [offset, 4])?.try_into().expect("4 bytes")) as usize)
}
fn triples(data: &[u8]) -> Vec<[f32; 3]> {
    data.chunks_exact(12)
        .map(|bytes| {
            std::array::from_fn(|i| {
                f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4 bytes"))
            })
        })
        .collect()
}
fn layer(binary: &[u8], spec: Layer) -> Result<Surface, String> {
    let result = Surface {
        at: triples(get(binary, spec.pos)?),
        normal: triples(get(binary, spec.nrm)?),
        colors: triples(get(binary, spec.col)?),
        joints: get(binary, spec.si)?
            .chunks_exact(4)
            .map(|x| std::array::from_fn(|i| u16::from(x[i])))
            .collect(),
        weights: get(binary, spec.sw)?
            .chunks_exact(16)
            .map(|bytes| {
                std::array::from_fn(|i| {
                    f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4 bytes"))
                })
            })
            .collect(),
        indices: get(binary, spec.idx)?
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().expect("4 bytes")))
            .collect(),
        morphs: Vec::new(),
    };
    result.check()?;
    Ok(result)
}

fn sample_texture(image: &image::RgbaImage, uv: [f32; 2]) -> [f32; 3] {
    let x = (uv[0].clamp(0.0, 1.0) * (image.width() - 1) as f32).round() as u32;
    let y = (uv[1].clamp(0.0, 1.0) * (image.height() - 1) as f32).round() as u32;
    let pixel = image.get_pixel(x, y);
    std::array::from_fn(|i| {
        let s = f32::from(pixel[i]) / 255.0;
        if s < 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    })
}

pub struct V5 {
    body: Surface,
    details: Vec<Surface>,
    oral_surface: Option<usize>,
    upper_surfaces: Vec<usize>,
    skeleton: Surface,
    muscles: Surface,
    heads: [Vec3; 21],
    parents: [Option<usize>; 21],
    pub ground: f32,
    pub height: f32,
}

impl V5 {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let read = |name| {
            let path = dir.join(name);
            std::fs::read(&path).map_err(|e| format!("V5 asset {}: {e}", path.display()))
        };
        let body_file = read("body.glb")?;
        let asset = load_glb_or_gltf_bytes(&body_file).map_err(|e| e.to_string())?;
        let world = asset.compute_node_world_matrices();
        let skin = asset.skins.first().ok_or("V5 body must have a skin")?;
        if skin.joints.len() != NAMES.len()
            || skin
                .joints
                .iter()
                .zip(NAMES)
                .any(|(node, name)| asset.nodes[*node].name.as_deref() != Some(name))
        {
            return Err("V5 exported joint order does not match its anatomy layer format".into());
        }
        let heads = std::array::from_fn(|i| world[skin.joints[i]].w_axis.truncate());
        let parents = std::array::from_fn(|i| {
            asset.nodes[skin.joints[i]]
                .parent
                .and_then(|id| skin.joints.iter().position(|&joint| joint == id))
        });
        if parents
            .iter()
            .enumerate()
            .any(|(i, p)| p.is_some_and(|p| p >= i))
        {
            return Err("V5 skin joint tree must place parents first".into());
        }

        let glb = gltf::Gltf::from_slice(&body_file).map_err(|e| e.to_string())?;
        let blob = glb.blob.as_deref().ok_or("V5 GLB has no binary chunk")?;
        let doc = glb.document;
        let images = doc
            .images()
            .map(|image| match image.source() {
                gltf::image::Source::View { view, .. } if view.buffer().index() == 0 => {
                    get(blob, [view.offset(), view.length()]).and_then(|bytes| {
                        image::load_from_memory(bytes)
                            .map(|im| im.to_rgba8())
                            .map_err(|e| e.to_string())
                    })
                }
                _ => Err("V5 GLB images must be embedded".into()),
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut surfaces = Vec::new();
        let mut body = None;
        let mut oral_surface = None;
        let mut upper_surfaces = Vec::new();
        for mesh in doc.meshes() {
            for primitive in mesh.primitives() {
                let is_body = mesh.name() == Some("Body");
                if primitive.mode() != gltf::mesh::Mode::Triangles {
                    return Err("V5 export must use indexed triangles".into());
                }
                let reader = primitive.reader(|b| (b.index() == 0).then_some(blob));
                let at: Vec<_> = reader
                    .read_positions()
                    .ok_or("missing V5 positions")?
                    .collect();
                let n = at.len();
                let normal = reader.read_normals().ok_or("missing V5 normals")?.collect();
                let joints = reader
                    .read_joints(0)
                    .map_or(vec![[4, 0, 0, 0]; n], |j| j.into_u16().collect());
                let weights = reader
                    .read_weights(0)
                    .map_or(vec![[1.0, 0.0, 0.0, 0.0]; n], |w| w.into_f32().collect());
                let indices = reader
                    .read_indices()
                    .ok_or("missing V5 indices")?
                    .into_u32()
                    .collect();
                let mut colors: Vec<_> = reader
                    .read_colors(0)
                    .map_or(vec![[1.0; 3]; n], |c| c.into_rgb_f32().collect());
                let pbr = primitive.material().pbr_metallic_roughness();
                let factor = pbr.base_color_factor();
                let texture = pbr
                    .base_color_texture()
                    .map(|t| &images[t.texture().source().index()]);
                let uvs: Vec<_> = reader
                    .read_tex_coords(0)
                    .map_or(vec![[0.0; 2]; n], |uv| uv.into_f32().collect());
                for (i, color) in colors.iter_mut().enumerate() {
                    let tex = texture.map_or([1.0; 3], |image| sample_texture(image, uvs[i]));
                    for channel in 0..3 {
                        color[channel] *= tex[channel] * factor[channel];
                    }
                }
                let mut morphs = Vec::new();
                if is_body {
                    let channel = [
                        (0.0, 0.8),
                        (0.0, 0.2),
                        (-1.0, 0.0),
                        (1.0, 0.8),
                        (2.0, 0.4),
                        (3.0, 0.45),
                        (4.0, 0.5),
                        (5.0, 1.0),
                    ];
                    for (target, (position, _, _)) in reader.read_morph_targets().enumerate() {
                        if let (Some((id, scale)), Some(position)) = (channel.get(target), position)
                        {
                            morphs.push((
                                (*id >= 0.0).then_some(*id as usize),
                                *scale,
                                position.collect(),
                            ));
                        }
                    }
                }
                let surface = Surface {
                    at,
                    normal,
                    colors,
                    joints,
                    weights,
                    morphs,
                    indices,
                };
                surface.check()?;
                if is_body {
                    body = Some(surface);
                } else {
                    if mesh.name() == Some("OralCavity") {
                        oral_surface = Some(surfaces.len());
                    }
                    if matches!(mesh.name(), Some("TearMeniscus" | "HairGroom")) {
                        upper_surfaces.push(surfaces.len());
                    }
                    surfaces.push(surface);
                }
            }
        }
        let body = body.ok_or("V5 Body mesh is missing")?;
        let ground = body.at.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let height = body.at.iter().map(|p| p[1] - ground).fold(0.0, f32::max);
        if !(1.2..=2.4).contains(&height) || heads[15].y <= ground {
            return Err("V5 must be an upright +Y human in metres".into());
        }
        let layers = read("layers.bin")?;
        if layers.get(..4) != Some(b"GSLY") {
            return Err("V5 layers must use GSLY".into());
        }
        let json_size = number(&layers, 4)?;
        let start = 8usize
            .checked_add(json_size)
            .ok_or("invalid V5 layer header")?;
        let meta: Layers =
            serde_json::from_slice(get(&layers, [8, json_size])?).map_err(|e| e.to_string())?;
        let binary = get(&layers, [start + 4, number(&layers, start)?])?;
        Ok(Self {
            body,
            details: surfaces,
            oral_surface,
            upper_surfaces,
            skeleton: layer(binary, meta.skeleton)?,
            muscles: layer(binary, meta.muscles)?,
            heads,
            parents,
            ground,
            height,
        })
    }

    pub fn landmarks(&self) -> BodyLandmarks {
        BodyLandmarks {
            stature: self.height,
            hip_height: self.heads[13].y - self.ground,
            shoulder_half_width: self.heads[6].x.abs(),
            hip_half_width: self.heads[13].x.abs(),
            shoulder_to_wrist: self.heads[6].distance(self.heads[7])
                + self.heads[7].distance(self.heads[8]),
        }
    }

    pub fn rest_positions(&self) -> &[[f32; 3]] {
        &self.body.at
    }

    pub fn upper_vertices(&self) -> impl Iterator<Item = (usize, [f32; 3])> + '_ {
        self.details
            .iter()
            .enumerate()
            .scan(self.body.at.len(), |start, (i, part)| {
                let base = *start;
                *start += part.at.len();
                Some((base, self.upper_surfaces.contains(&i).then_some(part)))
            })
            .flat_map(|(base, part)| {
                part.into_iter().flat_map(move |part| {
                    part.at.iter().enumerate().map(move |(i, &p)| (base + i, p))
                })
            })
    }

    pub fn wink(&self) -> Option<&[[f32; 3]]> {
        self.face_morph(1)
    }

    pub fn jaw_open(&self) -> Option<&[[f32; 3]]> {
        self.face_morph(5)
    }

    fn face_morph(&self, id: usize) -> Option<&[[f32; 3]]> {
        self.body
            .morphs
            .iter()
            .find_map(|(channel, _, delta)| (*channel == Some(id)).then_some(delta.as_slice()))
    }

    pub fn lower_oral_vertices(&self) -> Vec<usize> {
        let Some(index) = self.oral_surface else {
            return Vec::new();
        };
        let mouth = &self.details[index];
        let start = self.body.at.len()
            + self.details[..index]
                .iter()
                .map(|part| part.at.len())
                .sum::<usize>();
        let mut parent: Vec<_> = (0..mouth.at.len()).collect();
        fn root(parent: &[usize], mut i: usize) -> usize {
            while parent[i] != i {
                i = parent[i];
            }
            i
        }
        for [a, b, c] in mouth.triangles() {
            let head = root(&parent, a as usize);
            for adjacent in [b, c] {
                let neighbor = root(&parent, adjacent as usize);
                parent[neighbor] = head;
            }
        }
        let mut sections = vec![(0usize, 0.0f32, f32::NEG_INFINITY); mouth.at.len()];
        let mut front = f32::NEG_INFINITY;
        for (i, &[_, y, z]) in mouth.at.iter().enumerate() {
            let section = &mut sections[root(&parent, i)];
            section.0 += 1;
            section.1 += y;
            section.2 = section.2.max(z);
            front = front.max(z);
        }
        let moving = |&(count, _, z): &(usize, f32, f32)| count > 0 && z > front - 0.017;
        let means = sections
            .iter()
            .filter(|s| moving(s))
            .map(|&(n, y, _)| y / n as f32);
        let (low, high) = means.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), y| {
            (lo.min(y), hi.max(y))
        });
        let divide = (low + high) * 0.5;
        // The lower arch and tongue are separate connected surfaces.
        // Keep the upper arch and the deep throat hood on the head.
        (0..mouth.at.len())
            .filter(|&i| {
                let section = &sections[root(&parent, i)];
                moving(section) && section.1 / (section.0 as f32) < divide
            })
            .map(|i| start + i)
            .collect()
    }

    pub fn chair(&self) -> Seat {
        let (mats, _, _) = self.pose(1.0, true, true, 0.0);
        let hip_z = mats[0].transform_point3(self.heads[0]).z;
        Seat::new(self.ground, hip_z - 0.025)
    }

    pub fn pose(
        &self,
        depth: f32,
        planted: bool,
        chair: bool,
        relaxation: f32,
    ) -> ([Mat4; 21], f32, f32) {
        let t = depth * depth * (3.0 - 2.0 * depth);
        let rotation = |x: f32| Quat::from_rotation_x(x.to_radians());
        let rot = |x: f32| rotation(x * t);
        let mut angles = [Quat::IDENTITY; 21];
        for &(arm, elbow, side) in &[(6, 7, 1.0), (10, 11, -1.0)] {
            let along = self.heads[elbow] - self.heads[arm];
            let adduct = (along.x.abs().atan2(-along.y) - 8_f32.to_radians()).max(0.0);
            let lift = if chair { -38.0 } else { -83.0 };
            angles[arm] = rot(lift) * Quat::from_rotation_z(-side * adduct);
            if chair {
                angles[elbow] = rot(-21.0);
            }
        }
        let (thigh_angle, shin_angle, pelvis_pitch) = if chair {
            seat::supported_angles(relaxation)
        } else {
            (-90.0, if planted { 12.0 } else { 0.0 }, 0.0)
        };
        angles[0] = rot(pelvis_pitch);
        for &(thigh, shin, foot) in &[(13, 14, 15), (16, 17, 18)] {
            angles[thigh] = rot(thigh_angle - pelvis_pitch);
            angles[shin] = rot(shin_angle - thigh_angle);
            angles[foot] = rot(-shin_angle);
        }
        angles[1] = if chair {
            rotation(seat::trunk_degrees(t) - pelvis_pitch * t)
        } else {
            rot(if planted { 28.0 } else { 0.0 })
        };

        let length = self.heads[13].distance(self.heads[14]);
        let root = Mat4::from_translation(Vec3::NEG_Y * length * t);
        let mut mats = [Mat4::IDENTITY; 21];
        for (i, angle) in angles.into_iter().enumerate() {
            let pivot = self.heads[i];
            mats[i] = self.parents[i].map_or(root, |parent| mats[parent])
                * Mat4::from_translation(pivot)
                * Mat4::from_quat(angle)
                * Mat4::from_translation(-pivot);
        }
        if planted {
            let correction = 0.5
                * FEET
                    .into_iter()
                    .map(|i| self.heads[i] - mats[i].transform_point3(self.heads[i]))
                    .sum::<Vec3>();
            mats.iter_mut()
                .for_each(|m| *m = Mat4::from_translation(correction) * *m);
        }
        let difference = FEET.map(|i| mats[i].transform_point3(self.heads[i]) - self.heads[i]);
        let horizontal = difference
            .iter()
            .map(|p| p.x.hypot(p.z))
            .fold(0.0, f32::max)
            * 1000.0;
        let vertical = difference.iter().map(|p| p.y.abs()).fold(0.0, f32::max) * 1000.0;
        (mats, horizontal, vertical)
    }

    pub fn record_pelvis_shift(&self, depth: f32, mats: &[Mat4; 21], metrics: &mut ContactMetrics) {
        let (reference, _, _) = self.pose(depth, true, true, 0.0);
        let hip = self.heads[0];
        let shift = mats[0].transform_point3(hip) - reference[0].transform_point3(hip);
        let up = mats[0].transform_vector3(Vec3::Y);
        metrics.pelvis_pitch_degrees = up.z.atan2(up.y).to_degrees();
        metrics.pelvis_vertical_shift_mm = shift.y * 1000.0;
        metrics.pelvis_forward_shift_mm = shift.z * 1000.0;
    }

    pub fn skin(
        &self,
        mats: &[Mat4; 21],
        face: &FaceMuscles,
        delta: &[[f32; 3]],
        mesh: &mut Mesh,
        contact: Option<(&mut Seat, bool)>,
    ) -> (f32, Option<ContactMetrics>) {
        mesh.clear();
        mesh.extend_surface(
            self.body.vertices(mats, face, delta, 1.0),
            self.body.triangles(),
        );
        let contact_metrics = contact.map(|(seat, enabled)| {
            seat.advance(mesh, super::scene::DT, enabled);
            if enabled {
                seat.deform(mesh, true);
            }
            seat.skin_metrics(mesh)
        });
        let sole = mesh.min_y();
        for part in &self.details {
            mesh.extend_surface(part.vertices(mats, face, &[], 1.0), part.triangles());
        }
        ((sole - self.ground) * 1000.0, contact_metrics)
    }

    pub fn cutaway(&self, mats: &[Mat4; 21], bones: &mut Mesh, muscles: Option<&mut Mesh>) {
        let face = &FaceMuscles::default();
        bones.clear();
        bones.extend_surface(
            self.skeleton.vertices(mats, face, &[], 2.0),
            self.skeleton.triangles(),
        );
        if let Some(mesh) = muscles {
            mesh.clear();
            mesh.extend_surface(
                self.muscles.vertices(mats, face, &[], 2.0),
                self.muscles.triangles(),
            );
        }
    }
}
