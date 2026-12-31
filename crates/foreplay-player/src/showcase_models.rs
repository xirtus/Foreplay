// SPDX-License-Identifier: MPL-2.0
//! Read-only local GLB mounts. An absent optional model keeps the procedural
//! actor. A present but invalid model is a load error, including in the gallery.
mod caiman;
mod coachwork;
mod gpu;
use crate::showcase_pose::{self, Pose};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_assets::glb::{GlbPrimitiveMode, LoadedGlbAsset, load_glb_or_gltf_bytes};
use foreplay_player::showcase::{
    Game,
    api::{Gesture, Item, Shape},
};
pub(crate) use gpu::Models;
use std::path::{Path, PathBuf};

const JOINTS: usize = 64;

fn mount_root() -> PathBuf {
    if let Some(p) = crate::local_apps::models() {
        return p;
    }
    let relative = "port_mounts/coastal-trials";
    if Path::new(relative).is_dir() {
        return PathBuf::from(relative);
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Point {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    joint: [u16; 4],
    weight: [f32; 4],
    base: [f32; 4],
    material: [f32; 2],
}

struct Source {
    actor: Shape,
    vehicle: Option<caiman::Caiman>,
    alpine: bool,
    asset: LoadedGlbAsset,
    skin: Option<usize>,
    min: Vec3,
    max: Vec3,
    vertices: Vec<Point>,
    indices: Vec<u32>,
    maps: [Option<image::RgbaImage>; 3],
}

fn maps(bytes: &[u8]) -> Result<[Option<image::RgbaImage>; 3], String> {
    // Geometry, skins and clips use the engine loader. glTF image views
    // retain their own material slots, regardless of image array order.
    let glb = foreplay_assets::parse_glb_from_slice_checked(bytes).map_err(|e| e.to_string())?;
    let bin = glb.bin.ok_or("Expected an embedded binary buffer")?;
    let doc = gltf::Document::from_json(
        gltf::json::deserialize::from_slice(&glb.json).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let mut result = [None, None, None];
    let mut textured = false;
    for mat in doc.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let bindings = [
            pbr.base_color_texture().map(|m| m.texture()),
            mat.normal_texture().map(|m| m.texture()),
            pbr.metallic_roughness_texture().map(|m| m.texture()),
        ];
        if bindings.iter().all(Option::is_none) {
            continue;
        }
        if textured || doc.materials().count() != 1 {
            return Err(
                "Trial actor needs one textured material or untextured material groups".into(),
            );
        }
        textured = true;
        for (i, texture) in bindings.into_iter().enumerate() {
            let Some(t) = texture else { continue };
            let gltf::image::Source::View { view, .. } = t.source().source() else {
                return Err("Trial textures must be embedded in the GLB".into());
            };
            let end = view
                .offset()
                .checked_add(view.length())
                .ok_or("Image length overflow")?;
            let raw = bin.get(view.offset()..end).ok_or("Truncated image")?;
            let mut reader = image::ImageReader::new(std::io::Cursor::new(raw))
                .with_guessed_format()
                .map_err(|e| e.to_string())?;
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(8192);
            limits.max_image_height = Some(8192);
            reader.limits(limits);
            let decoded = reader.decode().map_err(|e| e.to_string())?;
            result[i] = Some(if decoded.width().max(decoded.height()) > 2048 {
                decoded.thumbnail(2048, 2048).into_rgba8()
            } else {
                decoded.into_rgba8()
            });
        }
    }
    Ok(result)
}

impl Source {
    fn load(actor: Shape, path: &Path) -> Result<Self, String> {
        let meta = path.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.len() > 128 * 1024 * 1024 {
            return Err("Expected a GLB under 128 MiB".into());
        }
        let raw = std::fs::read(path).map_err(|e| e.to_string())?;
        let asset = load_glb_or_gltf_bytes(&raw).map_err(|e| e.to_string())?;
        let vehicle = (actor == Shape::Car
            && asset
                .nodes
                .iter()
                .any(|n| n.name.as_deref() == Some("Wheel_FL")))
        .then(|| caiman::Caiman::new(&asset))
        .transpose()?;
        let alpine = actor == Shape::Glider
            && [
                "Graphite",
                "Ivory enamel",
                "Deep ocean enamel",
                "Satin aluminium",
            ]
            .iter()
            .all(|name| asset.nodes.iter().any(|n| n.name.as_deref() == Some(*name)));
        let mut world = asset.compute_node_world_matrices();
        // The original Condor prop is parked with pre-turned front tires.
        // Bake straight axles before the live steering/spin palette.
        if let Some(car) = &vehicle
            && asset
                .nodes
                .iter()
                .any(|n| n.name.as_deref() == Some("Condor_Body"))
        {
            for node in &asset.nodes {
                if car.joint(node.index) != 0 {
                    world[node.index] =
                        Mat4::from_translation(world[node.index].transform_point3(Vec3::ZERO));
                }
            }
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = -min;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut skin = None;
        let rigged = matches!(actor, Shape::Hero | Shape::Skater);
        for node in &asset.nodes {
            let Some(id) = node.mesh_index else { continue };
            // The taxi's two LODs occupy identical space.
            if node.name.as_deref().is_some_and(|s| s.ends_with("_lod1")) {
                continue;
            }
            let mesh = asset.meshes.get(id).ok_or("Bad mesh index")?;
            let joints = if let Some(idx) = node.skin_index {
                if !rigged || skin.is_some_and(|s| s != idx) {
                    return Err("Unexpected skin layout".into());
                }
                skin = Some(idx);
                let len = asset.skins.get(idx).ok_or("Bad skin index")?.joints.len();
                if !(1..=JOINTS).contains(&len) {
                    return Err("Expected a rig with 1–64 joints".into());
                }
                len
            } else {
                if rigged {
                    return Err("The character needs skin weights".into());
                }
                1
            };
            // Skinned vertices receive joint_world * inverse_bind on the GPU.
            // Static multi-part aircraft need each node's local transform once.
            let transform = if rigged {
                Mat4::IDENTITY
            } else {
                world[node.index]
            };
            let normal = transform.inverse().transpose();
            for p in &mesh.primitives {
                if p.mode != GlbPrimitiveMode::Triangles || p.positions.len() != p.normals.len() {
                    return Err("Expected a triangle mesh with normals".into());
                }
                let mat = p.material_index.and_then(|i| asset.materials.get(i));
                let base = mat.map_or([1.; 4], |m| m.base_color_factor);
                let material = mat.map_or([0.6, 0.], |m| [m.roughness_factor, m.metallic_factor]);
                let finish = coachwork::finish(mat.and_then(|m| m.name.as_deref()).unwrap_or(""));
                let offset = vertices.len() as u32;
                for (i, xyz) in p.positions.iter().enumerate() {
                    let position = transform.transform_point3((*xyz).into());
                    let axis = normal
                        .transform_vector3(p.normals[i].into())
                        .normalize_or(Vec3::Y);
                    let (position, axis) =
                        if node.name.as_deref() == Some("Condor_Body") && vehicle.is_some() {
                            coachwork::roadworthy(finish, position, axis)
                        } else {
                            (position, axis)
                        };
                    let uv = if alpine || vehicle.is_some() {
                        [finish, 1.]
                    } else {
                        p.uvs.get(i).copied().unwrap_or([0.; 2])
                    };
                    if !position.is_finite()
                        || !axis.is_finite()
                        || !uv.iter().all(|v| v.is_finite())
                    {
                        return Err("Non-finite vertex in trial model".into());
                    }
                    min = min.min(position);
                    max = max.max(position);
                    let (joint, weight) = if rigged {
                        let j = *p.joints_0.get(i).ok_or("Missing JOINTS_0")?;
                        let w = *p.weights_0.get(i).ok_or("Missing WEIGHTS_0")?;
                        let sum = w.iter().sum::<f32>();
                        if j.iter().any(|v| *v as usize >= joints)
                            || w.iter().any(|v| *v < 0.)
                            || !sum.is_finite()
                            || sum <= 0.
                        {
                            return Err("Invalid joint weights".into());
                        }
                        (j, w.map(|v| v / sum))
                    } else if vehicle.is_some() && node.name.as_deref() == Some("SteeringWheel") {
                        ([5, 0, 0, 0], [1., 0., 0., 0.])
                    } else if alpine {
                        (
                            [coachwork::prop_joint(finish, position), 0, 0, 0],
                            [1., 0., 0., 0.],
                        )
                    } else {
                        (
                            [vehicle.as_ref().map_or(0, |c| c.joint(node.index)), 0, 0, 0],
                            [1., 0., 0., 0.],
                        )
                    };
                    vertices.push(Point {
                        position: position.to_array(),
                        normal: axis.to_array(),
                        uv,
                        joint,
                        weight,
                        base,
                        material,
                    });
                }
                if let Some(list) = &p.indices {
                    if list.len() % 3 != 0 || list.iter().any(|&i| i as usize >= p.positions.len())
                    {
                        return Err("Invalid triangle indices".into());
                    }
                    indices.extend(list.iter().map(|i| i + offset));
                } else if p.positions.len() % 3 == 0 {
                    indices.extend(offset..vertices.len() as u32);
                } else {
                    return Err("Incomplete triangle".into());
                }
            }
        }
        if indices.is_empty() || (max - min).min_element() <= 0.0001 {
            return Err("Actor has no volume".into());
        }
        let maps = maps(&raw)?;
        if vehicle.is_some() {
            coachwork::occlusion(&mut vertices, &indices, min, max);
        }
        Ok(Self {
            actor,
            vehicle,
            alpine,
            asset,
            skin,
            min,
            max,
            vertices,
            indices,
            maps,
        })
    }

    fn pose(&self, item: &Item, time: f32, motion: f32) -> Result<Object, String> {
        use std::f32::consts::{FRAC_PI_2, PI};
        let dimensions = self.max - self.min;
        let mut bones = [Mat4::IDENTITY.to_cols_array_2d(); JOINTS];
        let (scale, offset, yaw, anchor) = if let Some(skin) = self.skin {
            let skate = self.actor == Shape::Skater;
            let pose = if skate {
                Pose::Skate
            } else {
                match item.gesture {
                    Gesture::Guard => Pose::Guard,
                    Gesture::Cast => Pose::Cast,
                    Gesture::Moving => Pose::Walk,
                }
            };
            let palette = showcase_pose::palette(&self.asset, skin, pose, time, motion);
            if palette.len() != self.asset.skins[skin].joints.len()
                || !palette.iter().all(|m| m.is_finite())
            {
                return Err("Invalid pose for trial skin".into());
            }
            for (b, m) in bones.iter_mut().zip(palette) {
                *b = m.to_cols_array_2d();
            }
            // The skater's feet stay on the deck even when the body crouches.
            let base = item.position - item.rotation * Vec3::Y * item.size.y * 0.5;
            (
                Vec3::splat(if skate { 1.63 } else { item.size.y } / dimensions.y),
                Vec3::Y * self.min.y,
                if skate { FRAC_PI_2 } else { PI },
                base,
            )
        } else if self.alpine {
            for (b, m) in bones[1..=2]
                .iter_mut()
                .zip(coachwork::props(time, item.position.z))
            {
                *b = m.to_cols_array_2d();
            }
            // Uniform scale keeps the swept propeller discs circular.
            let base = item.position - item.rotation * Vec3::Y * item.size.y * 0.5;
            (
                Vec3::splat(item.size.x / dimensions.x),
                Vec3::Y * self.min.y,
                PI,
                base,
            )
        } else if let Some(car) = &self.vehicle {
            for (b, m) in bones
                .iter_mut()
                .zip(car.pose(item.wheels[0], item.wheels[1]))
            {
                *b = m.to_cols_array_2d();
            }
            (
                Vec3::splat(0.90),
                Vec3::Y * self.min.y,
                0.,
                item.position - item.rotation * Vec3::Y * (item.size.y * 0.5),
            )
        } else {
            (
                item.size / dimensions,
                (self.min + self.max) * 0.5,
                PI,
                item.position,
            )
        };
        let model = Mat4::from_scale_rotation_translation(
            scale,
            item.rotation * Quat::from_rotation_y(yaw),
            anchor,
        ) * Mat4::from_translation(-offset);
        let flash = if item.shape == Shape::Hero && item.color == 0xff6254 {
            1.
        } else {
            0.
        };
        Ok(Object {
            model: model.to_cols_array_2d(),
            normal: model.inverse().transpose().to_cols_array_2d(),
            effect: [
                flash,
                if self.alpine {
                    1.
                } else if self.vehicle.is_some() {
                    2.
                } else {
                    0.
                },
                0.,
                0.,
            ],
            bones,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Object {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 4],
    effect: [f32; 4],
    bones: [[[f32; 4]; 4]; JOINTS],
}
