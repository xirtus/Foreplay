// SPDX-License-Identifier: MPL-2.0
//! Read-only preview of the authored Fantasia player and its original skeleton.
//! The asset is mounted from a local checkout and is outside the release pack.

use std::{
    cell::RefCell,
    collections::HashMap,
    path::{Path, PathBuf},
};

use bevy_math::{FloatExt, Mat4, Quat, Vec3, vec3};
use foreplay_assets::{GlbPrimitiveMode, load_glb_or_gltf_bytes};
use gltf::texture::WrappingMode;
use image::RgbImage;
use serde::Deserialize;

use super::{Game, Mode, Vertex};

const MAX_BYTES: u64 = 24 * 1024 * 1024;
const MAX_VERTICES: usize = 65_535;
const MAX_INDICES: usize = 240_000;
const MAX_TEXTURE_SIDE: u32 = 4096;
const SIBLING_PLAYER: &str = "../../../../j3games/fantasia/public/assets/tinkerbell.glb";

struct SkinVertex {
    position: Vec3,
    normal: Vec3,
    color: [f32; 3],
    joints: [u16; 4],
    weights: [f32; 4],
    wing: bool,
}

struct JointNode {
    parent: Option<usize>,
    name: String,
    local: Mat4,
    world_rotation: Quat,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Motion {
    Idle,
    Walk,
    Run,
    Hover,
    Flight,
    Glide,
    Fall,
    Ascend,
    Descend,
}

impl Motion {
    const SOURCE: [(Self, &'static str); 9] = [
        (Self::Idle, "idle"),
        (Self::Walk, "walkF"),
        (Self::Run, "runF"),
        (Self::Hover, "flyNormalIdle"),
        (Self::Flight, "flyNormalForwardmove"),
        (Self::Glide, "flyBoost"),
        (Self::Fall, "jumpFall"),
        (Self::Ascend, "flyNormalUpmove"),
        (Self::Descend, "flyNormalDownmove"),
    ];

    fn for_player(mode: Mode, speed: f32, vertical: f32) -> (Self, f32) {
        match mode {
            Mode::Grind => (Self::Idle, 0.0),
            Mode::Glide => (Self::Glide, 1.0),
            Mode::Airborne => (Self::Fall, 1.0),
            Mode::Flight if vertical > 2.2 => (Self::Ascend, 1.0),
            Mode::Flight if vertical < -2.2 => (Self::Descend, 1.0),
            Mode::Flight if speed < 1.3 => (Self::Hover, 1.0),
            Mode::Flight => (Self::Flight, (speed / 14.0).clamp(0.75, 1.4)),
            Mode::Walking | Mode::Branch if speed < 0.12 => (Self::Idle, 1.0),
            Mode::Walking | Mode::Branch if speed < 3.7 => {
                (Self::Walk, (speed / 1.9).clamp(0.15, 1.8))
            }
            Mode::Walking | Mode::Branch => (Self::Run, (speed / 4.74).clamp(0.15, 1.8)),
        }
    }

    fn gait(self) -> bool {
        matches!(self, Self::Walk | Self::Run)
    }
}

#[derive(Deserialize)]
struct SourceMotions {
    version: u32,
    clips: HashMap<String, SourceClip>,
}

#[derive(Deserialize)]
struct SourceClip {
    duration: f32,
    #[serde(default, rename = "leftForward")]
    left_forward: f32,
    tracks: Vec<SourceTrack>,
}

#[derive(Deserialize)]
struct SourceTrack {
    name: String,
    times: Vec<f32>,
    values: Vec<f32>,
}

#[derive(Clone, Copy)]
struct JointTransform {
    scale: Vec3,
    rotation: Quat,
    position: Vec3,
}

impl JointTransform {
    fn from_matrix(matrix: Mat4) -> Self {
        let (scale, rotation, position) = matrix.to_scale_rotation_translation();
        Self {
            scale,
            rotation,
            position,
        }
    }

    fn blend(self, target: Self, weight: f32) -> Self {
        Self {
            scale: self.scale,
            rotation: self.rotation.slerp(target.rotation, weight),
            position: self.position.lerp(target.position, weight),
        }
    }

    fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }
}

enum Values {
    Rotation(Vec<Quat>),
    Position(Vec<Vec3>),
}

struct Track {
    joint: usize,
    times: Vec<f32>,
    values: Values,
}

impl Track {
    fn apply(&self, time: f32, pose: &mut [JointTransform]) {
        let upper = self
            .times
            .partition_point(|t| *t <= time)
            .clamp(1, self.times.len() - 1);
        let lower = upper - 1;
        let span = self.times[upper] - self.times[lower];
        let mix = if span > 1e-6 {
            ((time - self.times[lower]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let joint = &mut pose[self.joint];
        match &self.values {
            Values::Rotation(values) => joint.rotation = values[lower].slerp(values[upper], mix),
            Values::Position(values) => joint.position = values[lower].lerp(values[upper], mix),
        }
    }
}

struct Clip {
    duration: f32,
    left_forward: f32,
    tracks: Vec<Track>,
}

struct Playback {
    active: Option<Motion>,
    last_elapsed: f32,
    time: f32,
    since_switch: f32,
    from: Vec<JointTransform>,
    displayed: Vec<JointTransform>,
    target: Vec<JointTransform>,
}

struct Motions {
    clips: HashMap<Motion, Clip>,
    bind: Vec<JointTransform>,
    playback: RefCell<Playback>,
}

impl Motions {
    fn load(path: &Path, nodes: &[JointNode]) -> Result<Self, String> {
        let metadata = std::fs::metadata(path).map_err(|e| e.to_string())?;
        if !metadata.is_file() || metadata.len() > 8 * 1024 * 1024 {
            return Err("Fantasia motion bundle exceeds the preview budget".into());
        }
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let mut source: SourceMotions =
            serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if source.version != 1 {
            return Err("Fantasia motion bundle requires a different reader".into());
        }
        // The browser bundle records the glTF node names after Three.js removes
        // punctuation reserved by its track-name grammar.
        let names: HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .map(|(index, node)| {
                let name: String = node
                    .name
                    .chars()
                    .filter(|c| !matches!(*c, '[' | ']' | '.' | ':' | '/'))
                    .map(|c| if c.is_whitespace() { '_' } else { c })
                    .collect();
                (name, index)
            })
            .collect();
        let mut clips = HashMap::new();
        for (motion, name) in Motion::SOURCE {
            let clip = source
                .clips
                .remove(name)
                .ok_or_else(|| format!("Missing motion {name}"))?;
            if !clip.duration.is_finite() || clip.duration <= 0.0 || !clip.left_forward.is_finite()
            {
                return Err(format!("Invalid duration or phase for motion {name}"));
            }
            let mut tracks = Vec::new();
            for track in clip.tracks {
                let Some((node_name, property)) = track.name.rsplit_once('.') else {
                    continue;
                };
                let Some(&joint) = names.get(node_name) else {
                    continue;
                };
                let stride = match property {
                    "quaternion" => 4,
                    "position" => 3,
                    _ => continue,
                };
                if track.times.len() < 2
                    || track.values.len() != stride * track.times.len()
                    || track
                        .times
                        .iter()
                        .chain(&track.values)
                        .any(|v| !v.is_finite())
                    || track.times.windows(2).any(|t| t[0] > t[1])
                {
                    return Err(format!("Malformed motion track {} for {name}", track.name));
                }
                let values = if stride == 4 {
                    let mut values = Vec::with_capacity(track.times.len());
                    for q in track.values.chunks_exact(4) {
                        let rotation = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
                        if rotation.length_squared() < 1e-8 {
                            return Err(format!("Invalid quaternion in {name}"));
                        }
                        values.push(rotation.normalize());
                    }
                    Values::Rotation(values)
                } else {
                    Values::Position(track.values.chunks_exact(3).map(Vec3::from_slice).collect())
                };
                tracks.push(Track {
                    joint,
                    times: track.times,
                    values,
                });
            }
            if tracks.len() < 10 {
                return Err(format!(
                    "Rig for {name} does not match the mounted character"
                ));
            }
            clips.insert(
                motion,
                Clip {
                    duration: clip.duration,
                    left_forward: clip.left_forward,
                    tracks,
                },
            );
        }
        let bind: Vec<_> = nodes
            .iter()
            .map(|node| JointTransform::from_matrix(node.local))
            .collect();
        let playback = RefCell::new(Playback {
            active: None,
            last_elapsed: f32::NEG_INFINITY,
            time: 0.0,
            since_switch: 0.0,
            from: bind.clone(),
            displayed: bind.clone(),
            target: bind.clone(),
        });
        Ok(Self {
            clips,
            bind,
            playback,
        })
    }

    fn pose(
        &self,
        mode: Mode,
        speed: f32,
        vertical: f32,
        elapsed: f32,
    ) -> std::cell::Ref<'_, [JointTransform]> {
        let (motion, rate) = Motion::for_player(mode, speed, vertical);
        let clip = &self.clips[&motion];
        {
            let playback = &mut *self.playback.borrow_mut();
            let gap = elapsed - playback.last_elapsed;
            let continuous = (0.0..=0.25).contains(&gap);
            let dt = if continuous { gap } else { 0.0 };
            let blend_seconds = if motion.gait() { 0.18 } else { 0.14 };
            if !continuous {
                playback.time = (elapsed * rate).rem_euclid(clip.duration);
                playback.since_switch = blend_seconds;
            } else if playback.active != Some(motion) {
                playback.time = match playback.active {
                    Some(previous) if previous.gait() && motion.gait() => {
                        playback.time / self.clips[&previous].duration * clip.duration
                    }
                    _ => 0.0,
                };
                playback.since_switch = 0.0;
                playback.from.clone_from(&playback.displayed);
            }
            playback.active = Some(motion);
            playback.last_elapsed = elapsed;
            playback.time = (playback.time + dt * rate).rem_euclid(clip.duration);
            playback.since_switch += dt;
            let sample_time = if motion.gait() {
                (playback.time + clip.left_forward * clip.duration).rem_euclid(clip.duration)
            } else {
                playback.time
            };
            playback.target.clone_from(&self.bind);
            for track in &clip.tracks {
                track.apply(sample_time, &mut playback.target);
            }
            let t = (playback.since_switch / blend_seconds).min(1.0);
            let weight = t * t * (3.0 - 2.0 * t);
            for (joint, (from, target)) in playback
                .displayed
                .iter_mut()
                .zip(playback.from.iter().zip(&playback.target))
            {
                *joint = from.blend(*target, weight);
            }
        }
        std::cell::Ref::map(self.playback.borrow(), |playback| &playback.displayed[..])
    }
}

pub(super) struct Traveler {
    source: Vec<SkinVertex>,
    indices: Vec<u32>,
    nodes: Vec<JointNode>,
    hierarchy: Vec<usize>,
    skin_nodes: Vec<usize>,
    inverse_bind: Vec<Mat4>,
    min_height: f32,
    scale: f32,
    motions: Option<Motions>,
}

pub(super) fn load(asset_root: Option<&Path>) -> Result<Option<Traveler>, String> {
    let supplied = std::env::var_os("FANTASIA_PLAYER_GLB").map(PathBuf::from);
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join(SIBLING_PLAYER);
    let path = supplied
        .or_else(|| asset_root.map(|root| root.join("tinkerbell.glb")))
        .or_else(|| sibling.is_file().then_some(sibling));
    let Some(path) = path else {
        return Ok(None);
    };
    Traveler::from_path(&path).map(Some)
}

impl Traveler {
    fn from_path(path: &Path) -> Result<Self, String> {
        let metadata = std::fs::metadata(path).map_err(|e| format!("{} · {e}", path.display()))?;
        if !metadata.is_file() || !(20..=MAX_BYTES).contains(&metadata.len()) {
            return Err(format!(
                "Fantasia player GLB size is outside the preview budget · {}",
                path.display()
            ));
        }
        let bytes = std::fs::read(path).map_err(|e| format!("{} · {e}", path.display()))?;
        let mut traveler = Self::decode(&bytes).map_err(|e| format!("{} · {e}", path.display()))?;
        let motions = path
            .with_file_name("animations")
            .join("fairy-traversal.json");
        if motions.is_file() {
            match Motions::load(&motions, &traveler.nodes) {
                Ok(preview) => traveler.motions = Some(preview),
                Err(error) => eprintln!(
                    "Fantasia player mounted with native fallback poses · {} · {error}",
                    motions.display()
                ),
            }
        }
        Ok(traveler)
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        let asset = load_glb_or_gltf_bytes(bytes).map_err(|e| e.to_string())?;
        let skin = asset
            .skins
            .first()
            .ok_or("Fantasia player has no authored skin")?;
        if asset.skins.len() != 1
            || !(1..=256).contains(&asset.nodes.len())
            || skin.joints.is_empty()
        {
            return Err("Fantasia preview expects a single player skin with a bounded rig".into());
        }
        let glb = foreplay_assets::parse_gltf_from_slice_checked(bytes).map_err(|e| e.to_string())?;
        let blob = glb
            .blob
            .as_deref()
            .ok_or("Fantasia player GLB has no embedded binary")?;
        let world = asset.compute_node_world_matrices();
        let nodes: Vec<_> = asset
            .nodes
            .iter()
            .enumerate()
            .map(|(index, node)| JointNode {
                parent: node.parent,
                name: node.name.clone().unwrap_or_default(),
                local: node.local_matrix(),
                world_rotation: world[index].to_scale_rotation_translation().1,
            })
            .collect();
        let hierarchy = hierarchy_order(&nodes)?;
        let inverse_bind = skin.inverse_bind_mat4s();
        if inverse_bind.len() != skin.joints.len()
            || inverse_bind.iter().any(|m| !m.is_finite())
            || skin.joints.iter().any(|&joint| joint >= world.len())
        {
            return Err("Fantasia player GLB has invalid joint bindings".into());
        }
        let rest: Vec<_> = skin
            .joints
            .iter()
            .zip(&inverse_bind)
            .map(|(&joint, inverse)| world[joint] * inverse)
            .collect();

        let mut textures = HashMap::new();
        let material_textures: Vec<_> = glb
            .materials()
            .map(|material| {
                material
                    .pbr_metallic_roughness()
                    .base_color_texture()
                    .map(|slot| {
                        let texture = slot.texture();
                        let sampler = texture.sampler();
                        (
                            texture.source().index(),
                            [sampler.wrap_s(), sampler.wrap_t()],
                        )
                    })
            })
            .collect();
        let glb_images: Vec<_> = glb.images().collect();
        let mut source = Vec::new();
        let mut indices = Vec::new();
        for node in &asset.nodes {
            let Some(mesh_index) = node.mesh_index else {
                continue;
            };
            if node.skin_index != Some(0) {
                continue;
            }
            let mesh = &asset.meshes[mesh_index];
            let wing = node.name.as_deref() == Some("Tinkerbell_Wings");
            for primitive in &mesh.primitives {
                let material = primitive
                    .material_index
                    .and_then(|index| asset.materials.get(index));
                // The mounted preview always wears the source's dress and shoes.
                // The source's hidden specialty geometry and invisible cornea do
                // not belong in the opaque pilot draw.
                if material.is_some_and(|m| {
                    m.name.as_deref() == Some("Tinkerbutt_gen") || m.base_color_factor[3] <= 0.01
                }) {
                    continue;
                }
                let count = primitive.positions.len();
                let ids = primitive
                    .indices
                    .as_deref()
                    .ok_or("Fantasia player surface is not indexed")?;
                if primitive.mode != GlbPrimitiveMode::Triangles
                    || count == 0
                    || !ids.len().is_multiple_of(3)
                    || ids.iter().any(|&i| i as usize >= count)
                    || [
                        primitive.normals.len(),
                        primitive.joints_0.len(),
                        primitive.weights_0.len(),
                    ] != [count; 3]
                    || source.len() + count > MAX_VERTICES
                    || indices.len() + ids.len() > MAX_INDICES
                {
                    return Err("Fantasia player surface exceeds the preview budget or has malformed attributes".into());
                }
                let factor = material.map_or([1.0; 4], |m| m.base_color_factor);
                let image_source = primitive
                    .material_index
                    .and_then(|index| material_textures.get(index).copied().flatten());
                let texture = if let Some((index, wrapping)) = image_source {
                    if let std::collections::hash_map::Entry::Vacant(entry) = textures.entry(index)
                    {
                        let source = glb_images
                            .get(index)
                            .ok_or("Fantasia player material references a missing image")?;
                        entry.insert(read_texture(source, blob)?);
                    }
                    Some((&textures[&index], wrapping))
                } else {
                    None
                };
                let base = source.len() as u32;
                for vertex in 0..count {
                    let position = Vec3::from_array(primitive.positions[vertex]);
                    let normal = Vec3::from_array(primitive.normals[vertex]);
                    let joints = primitive.joints_0[vertex];
                    let mut weights = primitive.weights_0[vertex];
                    let sum: f32 = weights.iter().sum();
                    if !position.is_finite()
                        || !normal.is_finite()
                        || joints.iter().any(|&joint| usize::from(joint) >= rest.len())
                        || weights
                            .iter()
                            .any(|&weight| !weight.is_finite() || weight < 0.0)
                        || sum <= 1e-6
                    {
                        return Err("Fantasia player has a malformed skin vertex".into());
                    }
                    weights.iter_mut().for_each(|weight| *weight /= sum);
                    let texture_rgb = match (texture, primitive.uvs.get(vertex)) {
                        (Some((texture, wrapping)), Some(&uv))
                            if uv.iter().all(|x| x.is_finite()) =>
                        {
                            sample(texture, uv, wrapping)
                        }
                        _ => [1.0; 3],
                    };
                    let color = std::array::from_fn(|i| texture_rgb[i] * factor[i]);
                    source.push(SkinVertex {
                        position,
                        normal,
                        color,
                        joints,
                        weights,
                        wing,
                    });
                }
                indices.extend(ids.iter().map(|&index| base + index));
            }
        }

        let (min_height, max_height) = source
            .iter()
            .map(|v| skinned(v, &rest, v.position, v.normal).0.y)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), y| {
                (low.min(y), high.max(y))
            });
        let height = max_height - min_height;
        if !(0.1..=5.0).contains(&height) || !source.iter().any(|v| v.wing) || indices.is_empty() {
            return Err("Fantasia player bounds or wing surface are invalid".into());
        }
        Ok(Self {
            source,
            indices,
            nodes,
            hierarchy,
            skin_nodes: skin.joints.clone(),
            inverse_bind,
            min_height,
            scale: 1.72 / height,
            motions: None,
        })
    }

    pub(super) fn indices(&self) -> &[u32] {
        &self.indices
    }

    pub(super) fn vertex_count(&self) -> usize {
        self.source.len()
    }

    pub(super) fn build(&self, game: &Game, output: &mut Vec<Vertex>) {
        let up = game.player.up.normalize_or(Vec3::Y);
        let planar = |direction: Vec3| direction - up * direction.dot(up);
        let forward = planar(game.player.heading)
            .try_normalize()
            .or_else(|| planar(game.forward()).try_normalize())
            .unwrap_or_else(|| up.any_orthonormal_vector());
        let right = up.cross(forward).normalize();
        let mode = game.player.mode;
        let time = game.elapsed;
        let speed = game.player.velocity.length();
        let cadence = time * 8.2;
        let grounded = matches!(mode, Mode::Walking | Mode::Branch);
        let flying = matches!(mode, Mode::Flight | Mode::Glide);
        let grinding = mode == Mode::Grind;
        let effort = (speed / 5.4).clamp(0.0, 1.0);
        let bend = if grinding {
            0.19
        } else if flying {
            (speed / 30.0).min(0.54)
        } else {
            0.04 * effort
        };
        let pitch = Quat::from_axis_angle(right, bend);
        let lean = if grinding {
            0.055 * (2.3 * time).sin()
        } else {
            0.0
        };
        let pose = Quat::from_axis_angle(forward, lean) * pitch;
        let basis = |point: Vec3| right * point.x + up * point.y + forward * point.z;

        let authored = self
            .motions
            .as_ref()
            .map(|motions| motions.pose(mode, speed, game.player.velocity.dot(up), time));
        let mut globals = vec![Mat4::IDENTITY; self.nodes.len()];
        for &index in &self.hierarchy {
            let node = &self.nodes[index];
            let mut local = authored
                .as_ref()
                .map_or(node.local, |pose| pose[index].matrix());
            let side = if node.name.ends_with(".R") { -1.0 } else { 1.0 };
            let stride = cadence.sin() * side * effort;
            let (axis, angle) = match node.name.as_str() {
                "thigh.bend.L" | "thigh.bend.R" => (
                    Vec3::X,
                    if grounded {
                        stride * -0.43
                    } else if grinding {
                        -0.42
                    } else {
                        0.33
                    },
                ),
                "shin.L" | "shin.R" => (
                    Vec3::X,
                    if grounded {
                        (stride * -0.3).max(0.0)
                    } else if grinding {
                        0.62
                    } else {
                        0.43
                    },
                ),
                "upper_arm.bend.L" | "upper_arm.bend.R" if grinding => (Vec3::Z, side * 0.47),
                "upper_arm.bend.L" | "upper_arm.bend.R" => {
                    (Vec3::X, if grounded { stride * 0.34 } else { 0.21 })
                }
                "forearm.bend.L" | "forearm.bend.R" => (
                    Vec3::X,
                    if grinding {
                        -0.33
                    } else if flying {
                        -0.21
                    } else {
                        -0.07
                    },
                ),
                "head" => (Vec3::X, -0.15 * bend),
                _ => (Vec3::X, 0.0),
            };
            if angle != 0.0 && (authored.is_none() || grinding) {
                local *= Mat4::from_axis_angle(node.world_rotation.conjugate() * axis, angle);
            }
            globals[index] = node.parent.map_or(local, |parent| globals[parent] * local);
        }
        let palette: Vec<_> = self
            .skin_nodes
            .iter()
            .zip(&self.inverse_bind)
            .map(|(&joint, inv)| globals[joint] * inv)
            .collect();
        let beat = if mode == Mode::Flight {
            0.33 * (16.0 * time).sin()
        } else {
            0.044 * (3.2 * time).sin()
        };
        let fold = if grounded {
            0.28
        } else if grinding {
            0.10
        } else {
            -0.34
        };
        let wings = [-1.0, 1.0].map(|side| {
            (
                Quat::from_rotation_y(side * (fold + beat)),
                vec3(side * 0.07, 1.17, -0.14),
            )
        });
        output.clear();
        output.reserve(self.source.len());
        let mut support_distance = f32::INFINITY;
        for v in &self.source {
            let mut position = v.position;
            let mut normal = v.normal;
            if v.wing {
                let (flap, pivot) = wings[usize::from(position.x >= 0.0)];
                position = flap * (position - pivot) + pivot;
                normal = flap * normal;
            }
            let (position, normal) = skinned(v, &palette, position, normal);
            let local = (position - Vec3::Y * self.min_height) * self.scale;
            // Bank about the traveler's centre above the support surface.
            let pivot = up * 0.70;
            let world = game.player.feet + pivot + pose * (basis(local) - pivot);
            if !v.wing {
                support_distance = support_distance.min((world - game.player.feet).dot(up));
            }
            output.push(Vertex {
                position: world.to_array(),
                normal: (pose * basis(normal)).normalize_or(up).to_array(),
                color: v.color,
                material: 0,
            });
        }
        if grounded || grinding {
            let lift = up * (-support_distance).clamp(-0.12, 0.12);
            for vertex in output {
                vertex.position = (Vec3::from_array(vertex.position) + lift).to_array();
            }
        }
    }
}

fn hierarchy_order(nodes: &[JointNode]) -> Result<Vec<usize>, String> {
    let mut order = Vec::with_capacity(nodes.len());
    let mut emitted = vec![false; nodes.len()];
    while order.len() < nodes.len() {
        let len = order.len();
        for (index, node) in nodes.iter().enumerate() {
            if !emitted[index]
                && node
                    .parent
                    .is_none_or(|parent| emitted.get(parent) == Some(&true))
            {
                order.push(index);
                emitted[index] = true;
            }
        }
        if order.len() == len {
            return Err("Fantasia player skeleton contains a cycle".into());
        }
    }
    Ok(order)
}

fn skinned(v: &SkinVertex, palette: &[Mat4], position: Vec3, normal: Vec3) -> (Vec3, Vec3) {
    let mut blended_position = Vec3::ZERO;
    let mut blended_normal = Vec3::ZERO;
    for (&joint, &weight) in v.joints.iter().zip(&v.weights) {
        if weight > 0.0 {
            let matrix = palette[usize::from(joint)];
            blended_position += matrix.transform_point3(position) * weight;
            blended_normal += matrix.transform_vector3(normal) * weight;
        }
    }
    (blended_position, blended_normal)
}

fn read_texture(source: &gltf::Image<'_>, blob: &[u8]) -> Result<RgbImage, String> {
    let gltf::image::Source::View { view, .. } = source.source() else {
        return Err("Fantasia player preview requires embedded images".into());
    };
    let encoded = blob
        .get(view.offset()..view.offset().saturating_add(view.length()))
        .ok_or("Fantasia player texture is truncated")?;
    let reader = image::ImageReader::new(std::io::Cursor::new(encoded))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_TEXTURE_SIDE);
    limits.max_image_height = Some(MAX_TEXTURE_SIDE);
    limits.max_alloc = Some(64 * 1024 * 1024);
    let mut reader = reader;
    reader.limits(limits);
    reader
        .decode()
        .map(|image| image.into_rgb8())
        .map_err(|e| e.to_string())
}

fn sample(image: &RgbImage, uv: [f32; 2], wrapping: [WrappingMode; 2]) -> [f32; 3] {
    fn texel_indices(uv: f32, size: u32, wrap: WrappingMode) -> (u32, u32, f32) {
        let uv = match wrap {
            WrappingMode::Repeat => uv.rem_euclid(1.0),
            WrappingMode::MirroredRepeat => 1.0 - (1.0 - uv.rem_euclid(2.0)).abs(),
            WrappingMode::ClampToEdge => uv.clamp(0.0, 1.0),
        };
        let position = uv * size as f32 - 0.5;
        let floor = position.floor();
        let index = |x: i64| match wrap {
            WrappingMode::Repeat => x.rem_euclid(i64::from(size)) as u32,
            _ => x.clamp(0, i64::from(size - 1)) as u32,
        };
        (
            index(floor as i64),
            index(floor as i64 + 1),
            position - floor,
        )
    }
    let (x0, x1, sx) = texel_indices(uv[0], image.width(), wrapping[0]);
    let (y0, y1, sy) = texel_indices(uv[1], image.height(), wrapping[1]);
    let linear = |component: u8| {
        let s = f32::from(component) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    std::array::from_fn(|i| {
        let low = linear(image.get_pixel(x0, y0)[i]).lerp(linear(image.get_pixel(x1, y0)[i]), sx);
        let high = linear(image.get_pixel(x0, y1)[i]).lerp(linear(image.get_pixel(x1, y1)[i]), sx);
        low.lerp(high, sy)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_pilot_loads_and_uses_embedded_colors() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(SIBLING_PLAYER);
        if !source.is_file() {
            return;
        }
        let traveler = Traveler::from_path(&source).unwrap();
        assert_eq!(traveler.skin_nodes.len(), 73);
        assert!(traveler.vertex_count() > 10_000 && traveler.vertex_count() < MAX_VERTICES);
        assert!(traveler.indices().len() > 90_000 && traveler.indices().len() < MAX_INDICES);
        assert!(
            traveler
                .source
                .iter()
                .any(|v| v.color[1] > v.color[0] * 1.4 && !v.wing)
        );
        assert!(traveler.source.iter().any(|v| v.wing));
        let arms: Vec<_> = traveler
            .source
            .iter()
            .filter(|v| !v.wing && v.position.x.abs() > 0.22 && (0.8..1.12).contains(&v.position.y))
            .collect();
        assert!(arms.len() > 100);
        let warm_skin = arms
            .iter()
            .filter(|v| v.color[0] > 0.23 && v.color[0] > v.color[2] * 1.25)
            .count();
        assert!(
            warm_skin > arms.len() * 3 / 4,
            "authored arm texture should preserve warm color on tiled UVs"
        );
    }

    #[test]
    fn authored_tracks_bind_and_switch_from_the_displayed_pose() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(SIBLING_PLAYER);
        let bundle = source
            .with_file_name("animations")
            .join("fairy-traversal.json");
        if !source.is_file() || !bundle.is_file() {
            return;
        }
        let traveler = Traveler::from_path(&source).unwrap();
        let motions = traveler
            .motions
            .expect("authored traversal clips should bind");
        assert_eq!(motions.clips.len(), Motion::SOURCE.len());
        assert!(motions.clips.values().all(|clip| clip.tracks.len() == 21));
        let thigh = traveler
            .nodes
            .iter()
            .position(|node| node.name == "thigh.bend.L")
            .unwrap();
        let walk = motions.pose(Mode::Walking, 2.0, 0.0, 0.27)[thigh].rotation;
        let switch = motions.pose(Mode::Flight, 14.0, 0.0, 0.27)[thigh].rotation;
        let fly = motions.pose(Mode::Flight, 14.0, 0.0, 0.42)[thigh].rotation;
        assert!(switch.dot(walk).abs() > 0.9999);
        assert!(fly.dot(walk).abs() < 0.999);
    }

    #[test]
    fn srgb_sampling_averages_linear_intensity() {
        let image = RgbImage::from_raw(2, 1, vec![0, 0, 0, 255, 255, 255]).unwrap();
        assert_eq!(
            sample(&image, [0.5, 0.5], [WrappingMode::ClampToEdge; 2]),
            [0.5; 3]
        );
        assert_eq!(
            sample(&image, [3.25, 0.5], [WrappingMode::Repeat; 2]),
            [0.0; 3]
        );
        assert_eq!(
            sample(&image, [3.25, 0.5], [WrappingMode::ClampToEdge; 2]),
            [1.0; 3]
        );
        assert_eq!(
            sample(&image, [3.25, 0.5], [WrappingMode::MirroredRepeat; 2]),
            [1.0; 3]
        );
    }
}
