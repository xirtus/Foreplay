// SPDX-License-Identifier: MPL-2.0
//! The authored K10703 coach asset, grouped by the Kotor rig's moving parts.

use super::{Mesh, Vertex, mud_k10};
use bevy_math::{Mat4, Vec3};
use serde::Serialize;
use std::path::PathBuf;

pub(super) const BODY_SURFACE: u32 = 64;
pub(super) const GLASS_SURFACE: u32 = 65;
pub(super) const POSE_COUNT: usize = 9;
const LIMIT_TRIANGLES: usize = 750_000;

pub(super) struct Model {
    pub solid: Mesh,
    pub glass: Mesh,
    pub receipt: ModelReceipt,
}

#[derive(Serialize)]
pub(super) struct ModelReceipt {
    vehicle: &'static str,
    asset: PathBuf,
    content_fingerprint: String,
    solid_triangles: usize,
    glazing_triangles: usize,
    wheel_triangles: [usize; 4],
}

impl Model {
    pub fn load() -> Result<Self, String> {
        let path = std::env::var_os("CAUSEWAY_K10_GLB").map_or_else(
            || {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../docs/design/k10-coach/K10.glb")
            },
            PathBuf::from,
        );
        let bytes = std::fs::read(&path)
            .map_err(|error| format!("open Kotor K10 asset at {}: {error}", path.display()))?;
        let file = foreplay_assets::parse_gltf_from_slice_checked(&bytes)
            .map_err(|error| error.to_string())?;
        let blob = file
            .blob
            .as_deref()
            .ok_or("Kotor K10 requires a self-contained GLB")?;
        let scene = file
            .default_scene()
            .or_else(|| file.scenes().next())
            .ok_or("Kotor K10 GLB has no scene")?;
        let mut solid = Mesh::default();
        let mut glass = Mesh::default();
        let mut wheel_triangles = [0; 4];
        let orientation = Mat4::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        for node in scene.nodes() {
            collect(
                node,
                orientation,
                blob,
                &mut solid,
                &mut glass,
                &mut wheel_triangles,
            )?;
        }
        solid.validate()?;
        glass.validate()?;
        let solid_triangles = solid.indices.len() / 3;
        let glazing_triangles = glass.indices.len() / 3;
        if wheel_triangles.iter().any(|count| *count < 100)
            || solid_triangles + glazing_triangles > LIMIT_TRIANGLES
        {
            return Err("Kotor K10 asset does not contain a supported four-wheel mesh".into());
        }
        Ok(Self {
            solid,
            glass,
            receipt: ModelReceipt {
                vehicle: "1985 Chevrolet K10703",
                asset: path.canonicalize().unwrap_or(path),
                content_fingerprint: format!(
                    "{:016x}",
                    foreplay_player::embedded_pack::fnv1a_64(&bytes)
                ),
                solid_triangles,
                glazing_triangles,
                wheel_triangles,
            },
        })
    }
}

fn part(name: &str) -> (u32, Vec3) {
    if matches!(name, "Wiper_arm" | "Wiper_blade") {
        return (7, Vec3::ZERO);
    }
    if matches!(name, "Wiper_arm.001" | "Wiper_blade.001") {
        return (8, Vec3::ZERO);
    }
    // Mirrors the K10 native modular loader's FL/FR/RL/RR grouping. Hub-local
    // wheel coordinates match the live Kotor steering and rolling transforms.
    for (index, prefix) in ["FL.", "FR.", "RL.", "RR."].into_iter().enumerate() {
        let Some(name) = name.strip_prefix(prefix) else {
            continue;
        };
        let kind = name.split('.').next().unwrap_or(name);
        if name != "cap"
            && (kind.starts_with("wheel_")
                || matches!(
                    kind,
                    "tyre" | "sidewall" | "lip" | "wheel" | "hub" | "cap" | "vent" | "tread"
                ))
        {
            return (1 + index as u32, mud_k10::hub(index));
        }
        if matches!(
            kind,
            "disc" | "drum" | "U_leg" | "U_bridge" | "tab" | "clamp_plate" | "strike" | "low"
        ) {
            return (5 + (index / 2) as u32, Vec3::ZERO);
        }
    }
    if name.starts_with("F.")
        || name.starts_with("Knuckle")
        || name.starts_with("Caliper")
        || matches!(name, "Tie" | "L.steer" | "R.steer" | "Steering arm")
    {
        return (5, Vec3::ZERO);
    }
    if matches!(name, "R.tube" | "R.diff" | "R.cover") {
        return (6, Vec3::ZERO);
    }
    (0, Vec3::ZERO)
}

fn collect(
    node: gltf::Node<'_>,
    parent: Mat4,
    blob: &[u8],
    solid: &mut Mesh,
    glass: &mut Mesh,
    wheel_triangles: &mut [usize; 4],
) -> Result<(), String> {
    let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    let name = node.name().unwrap_or_default();
    if let Some(mesh) = node.mesh().filter(|_| !name.starts_with("Stock ")) {
        let (slot, origin) = part(name);
        let normals = transform.inverse().transpose();
        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                return Err(format!("Kotor K10 part {name} is not a triangle mesh"));
            }
            let material = primitive.material();
            let pbr = material.pbr_metallic_roughness();
            let [r, g, b, alpha] = pbr.base_color_factor();
            let (target, surface) = if material.alpha_mode() == gltf::material::AlphaMode::Blend {
                (&mut *glass, GLASS_SURFACE)
            } else {
                (&mut *solid, BODY_SURFACE)
            };
            let reader = primitive.reader(|buffer| (buffer.index() == 0).then_some(blob));
            let positions = reader
                .read_positions()
                .ok_or_else(|| format!("K10 part {name} has no positions"))?;
            let source_normals = reader
                .read_normals()
                .ok_or_else(|| format!("K10 part {name} has no normals"))?;
            let source_indices = reader
                .read_indices()
                .ok_or_else(|| format!("K10 part {name} is unindexed"))?;
            let base = target.vertices.len() as u32;
            for (position, normal) in positions.zip(source_normals) {
                let point = transform.transform_point3(Vec3::from(position)) - origin;
                let normal = normals
                    .transform_vector3(Vec3::from(normal))
                    .normalize_or(Vec3::Y);
                let mut vertex = Vertex::new(point, normal, [r, g, b], surface)
                    .with_uv(pbr.roughness_factor(), pbr.metallic_factor());
                vertex.hinge[0] = alpha;
                vertex.skin[0] = slot;
                let kind = name.split('.').nth(1).unwrap_or_default();
                vertex.skin[1] = u32::from(
                    (1..=4).contains(&slot)
                        && matches!(
                            kind,
                            "tyre"
                                | "sidewall"
                                | "tread"
                                | "wheel_shoulder_tread"
                                | "wheel_side_ridge"
                                | "wheel_lettering"
                        ),
                );
                target.vertices.push(vertex);
            }
            let first = target.indices.len();
            target
                .indices
                .extend(source_indices.into_u32().map(|index| base + index));
            if (1..=4).contains(&slot) {
                wheel_triangles[slot as usize - 1] += (target.indices.len() - first) / 3;
            }
        }
    }
    for child in node.children() {
        collect(child, transform, blob, solid, glass, wheel_triangles)?;
    }
    Ok(())
}
