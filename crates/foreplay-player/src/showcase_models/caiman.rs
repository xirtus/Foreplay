// SPDX-License-Identifier: MPL-2.0
//! Rigid wheel palette for RainGame's original Caimán. Node names and pivot
//! convention follow build_caiman_4x4 (lluvia-negra/tools/blender/build_vehicles.py)
//! and buildCaimanRig (lluvia-negra/src/actors.js). The actor faces -Z, +Y up.

use bevy_math::{Mat4, Vec3};
use foreplay_assets::glb::LoadedGlbAsset;

const WHEELS: [&str; 4] = ["Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"];

pub(super) struct Caiman {
    indices: [usize; 4],
    pub(super) hubs: [Vec3; 4],
    wheelbase: f32,
    half_track: f32,
}

impl Caiman {
    pub(super) fn new(asset: &LoadedGlbAsset) -> Result<Self, String> {
        let world = asset.compute_node_world_matrices();
        let mut indices = [0; 4];
        let mut hubs = [Vec3::ZERO; 4];
        for (slot, name) in WHEELS.into_iter().enumerate() {
            let mut matches = asset
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.name.as_deref() == Some(name));
            let (i, node) = matches
                .next()
                .ok_or_else(|| format!("Missing Caiman {name}"))?;
            if matches.next().is_some() || node.index != i || node.skin_index.is_some() {
                return Err(format!("Ambiguous or skinned Caiman {name}"));
            }
            let mesh = node
                .mesh_index
                .and_then(|id| asset.meshes.get(id))
                .ok_or_else(|| format!("Missing Caiman {name} geometry"))?;
            // Measure the actual baked wheel, including the tread. A pivot
            // on the chassis origin would make the entire tire orbit the car.
            let hub = world[i].transform_point3(Vec3::ZERO);
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = -lo;
            for p in mesh.primitives.iter().flat_map(|p| &p.positions) {
                let v = world[i].transform_point3((*p).into()) - hub;
                if !v.is_finite() {
                    return Err(format!("Non-finite Caiman {name}"));
                }
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let extent = (hi - lo) * 0.5;
            if extent.min_element() <= 0.0
                || extent.x >= extent.y
                || (extent.y - extent.z).abs() > 0.05 * extent.y
                || (hi + lo).abs().max_element() > 0.1 * extent.y
            {
                return Err(format!(
                    "Expected a centered Caiman {name} with a lateral axle"
                ));
            }
            indices[slot] = i;
            hubs[slot] = hub;
        }
        let [fl, fr, rl, rr] = hubs;
        let wheelbase = ((rl.z - fl.z) + (rr.z - fr.z)) * 0.5;
        let half_track = (fr.x - fl.x) * 0.5;
        if fl.x >= fr.x || rl.x >= rr.x || fl.z >= rl.z || fr.z >= rr.z {
            return Err("Expected Caiman front wheels facing -Z and left wheels at -X".into());
        }
        Ok(Self {
            indices,
            hubs,
            wheelbase,
            half_track,
        })
    }

    pub(super) fn joint(&self, node_index: usize) -> u16 {
        self.indices
            .iter()
            .position(|&i| i == node_index)
            .map_or(0, |i| (i + 1) as u16)
    }

    /// Positive steering angles point left. The input describes a virtual
    /// central wheel. Both front axles intersect the same turning center on
    /// the rear axle line. Positive spin rolls the vehicle toward -Z.
    pub(super) fn pose(&self, steer_radians: f32, spin_radians: f32) -> [Mat4; 5] {
        let mut palette = [Mat4::IDENTITY; 5];
        let (sin, cos) = steer_radians.sin_cos();
        let roll = Mat4::from_rotation_x(-spin_radians);
        for (i, hub) in self.hubs.iter().copied().enumerate() {
            let rotation = if i < 2 {
                let x = if i == 0 {
                    -self.half_track
                } else {
                    self.half_track
                };
                let yaw = (self.wheelbase * sin).atan2(self.wheelbase * cos + x * sin);
                Mat4::from_rotation_y(yaw) * roll
            } else {
                roll
            };
            // Source::load already applied node_world to the vertex. Apply
            // only the change around the baked pivot, in actor-local metres.
            palette[i + 1] = Mat4::from_translation(hub) * rotation * Mat4::from_translation(-hub);
        }
        palette
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn stationary_hubs_and_common_turn_center_in_both_directions() {
        let rig = Caiman {
            indices: [12, 13, 14, 15],
            hubs: [
                Vec3::new(-0.78, 0.39, -1.28),
                Vec3::new(0.78, 0.39, -1.28),
                Vec3::new(-0.78, 0.39, 1.28),
                Vec3::new(0.78, 0.39, 1.28),
            ],
            wheelbase: 2.56,
            half_track: 0.78,
        };
        assert_eq!(rig.pose(0., 0.), [Mat4::IDENTITY; 5]);
        for steer in [0.31_f32, -0.31] {
            let pose = rig.pose(steer, FRAC_PI_2);
            assert_eq!(pose[0], Mat4::IDENTITY);
            let center = Vec3::new(-rig.wheelbase / steer.tan(), 0.39, 1.28);
            for (i, hub) in rig.hubs.into_iter().enumerate() {
                let transform = pose[i + 1];
                assert!(transform.transform_point3(hub).distance(hub) < 1e-6);
                let axle = transform.transform_vector3(Vec3::X);
                assert!(axle.cross(center - hub).length() < 1e-5);
                let top = transform.transform_vector3(Vec3::Y);
                assert!(top.z < -0.9);
                if i < 2 {
                    assert!(top.x * steer < 0.);
                } else {
                    assert_eq!(axle, Vec3::X);
                }
            }
        }
    }

    #[test]
    #[ignore = "set FOREPLAY_CAIMAN_GLB to the local RainGame fixture"]
    fn rain_game_fixture() {
        let bytes = std::fs::read(std::env::var_os("FOREPLAY_CAIMAN_GLB").unwrap()).unwrap();
        let mut asset = foreplay_assets::glb::load_glb_or_gltf_bytes(&bytes).unwrap();
        let rig = Caiman::new(&asset).unwrap();
        assert!((rig.wheelbase - 2.56).abs() < 0.001 && (rig.half_track - 0.78).abs() < 0.001);
        let world = asset.compute_node_world_matrices();
        let pose = rig.pose(0.23, FRAC_PI_2);
        let mut traveled = [0_f32; 5];
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = -min;
        for node in &asset.nodes {
            let joint = rig.joint(node.index);
            assert_eq!(
                joint > 0,
                node.name.as_deref().unwrap().starts_with("Wheel_")
            );
            let Some(mesh) = node.mesh_index else {
                continue;
            };
            for v in asset.meshes[mesh]
                .primitives
                .iter()
                .flat_map(|p| &p.positions)
            {
                let p = world[node.index].transform_point3((*v).into());
                let index = usize::from(joint);
                let moved = pose[index].transform_point3(p);
                traveled[index] = traveled[index].max(moved.distance(p));
                if index > 0 {
                    let pivot = rig.hubs[index - 1];
                    assert!((moved.distance(pivot) - p.distance(pivot)).abs() < 1e-5);
                }
                min = min.min(p);
                max = max.max(p);
            }
        }
        println!("Caiman bounds {min:?}..{max:?} size {:?}", max - min);
        assert_eq!(traveled[0], 0.);
        assert!(traveled[1..].iter().all(|&d| d > 0.5));
        assert!((max - min).distance(Vec3::new(1.84, 1.882, 4.222)) < 0.001);
        assert!(min.y.abs() < 0.001);
        asset.nodes[rig.indices[0]].name = None;
        assert!(Caiman::new(&asset).is_err());
    }
}
