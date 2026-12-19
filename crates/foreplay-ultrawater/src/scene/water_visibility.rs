//! Port of `src/scene/waterVisibility.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! which caustic targets have a receiver in view, and whether anything above
//! the water lies in the reflected frustum (so the planar reflection can be
//! skipped over open sea).
//!
//! The two caustic targets overlap across the 1.5-4 m crossfade in
//! `waveCaustic()`. Each receiver is tested only over the part of its box that
//! intersects that depth interval; a single island AABB would otherwise
//! include a large volume of empty air and open water.

use crate::engine::frustum::aabb_in_frustum_f64;
use crate::scene::floater_meshes::FloaterKind;
use crate::scene::floaters::FloaterBody;
use crate::scene::terrain::TerrainSystem;
pub use crate::water::caustics::{BOTH, DEEP, SHALLOW};

/// `intersects(planes, b, bottom, top)`.
fn intersects(planes: &[f32; 24], b: &[f64; 6], bottom: f64, top: f64) -> bool {
    let lo = bottom.max(b[1]);
    let hi = top.min(b[4]);
    lo <= hi && aabb_in_frustum_f64(planes, [b[0], lo, b[2]], [b[3], hi, b[5]])
}

/// `receivers(planes, boxes, mask)`.
fn receivers(planes: &[f32; 24], boxes: &[[f64; 6]], mut mask: u32) -> u32 {
    let mut i = 0;
    while i < boxes.len() && mask != BOTH {
        let b = &boxes[i];
        if mask & SHALLOW == 0 && intersects(planes, b, -4.0, 0.0) {
            mask |= SHALLOW;
        }
        if mask & DEEP == 0 && intersects(planes, b, f64::NEG_INFINITY, -1.5) {
            mask |= DEEP;
        }
        i += 1;
    }
    mask
}

/// `reflected(planes, boxes)`.
fn reflected(planes: &[f32; 24], boxes: &[[f64; 6]]) -> bool {
    boxes.iter().any(|b| intersects(planes, b, -0.5, f64::INFINITY))
}

/// The world box of a floating body (`sync`'s loop body, `body.waterBounds`).
/// Includes the rider and the bow, even in a steep bank: the model origin sits
/// near the waterline and is not necessarily the centre of the box, and the
/// rider can tilt the helmet a few centimetres above its rest pose.
pub fn body_water_bounds(body: &FloaterBody) -> [f64; 6] {
    let mat = &body.matrix;
    let (center, size) = (body.desc.center, body.desc.size);
    let half_height = 0.5 * size[1] + if body.kind == FloaterKind::JetSki { 0.05 } else { 0.0 };
    let mut b = [0.0; 6];
    for axis in 0..3 {
        let (x, y, z) = (mat[axis] as f64, mat[axis + 4] as f64, mat[axis + 8] as f64);
        let c = mat[axis + 12] as f64 + x * center[0] + y * center[1] + z * center[2];
        let r = 0.5 * (x.abs() * size[0] + z.abs() * size[2]) + y.abs() * half_height;
        b[axis] = c - r;
        b[axis + 3] = c + r;
    }
    b
}

/// `WaterVisibility`.
pub struct WaterVisibility {
    pub land: Vec<[f64; 6]>,
    pub receivers: Vec<[f64; 6]>,
    pub bodies: Vec<[f64; 6]>,
}

impl WaterVisibility {
    /// `new WaterVisibility(terrain)`.
    pub fn new(terrain: &TerrainSystem) -> Self {
        let s = &terrain.scenery;
        let mut land: Vec<[f64; 6]> = terrain.ter_tiles.iter().map(|t| t.aabb).collect();
        land.extend(terrain.rock_patches.iter().map(|p| p.bounds));
        land.extend(s.pebbles.tiles.iter().map(|t| t.bounds));
        land.push(s.pier_bounds);
        land.extend(s.groups.iter().map(|g| g.bounds));
        let mut receivers = vec![s.reef_bounds];
        receivers.extend(land.iter().filter(|b| b[1] <= 0.0).copied());
        Self { land, receivers, bodies: Vec::new() }
    }

    /// `sync(bodies)`.
    pub fn sync(&mut self, bodies: &[FloaterBody]) {
        self.bodies.clear();
        self.bodies.extend(bodies.iter().map(body_water_bounds));
    }

    /// `reflects(planes)`.
    pub fn reflects(&self, planes: &[f32; 24]) -> bool {
        reflected(planes, &self.bodies) || reflected(planes, &self.land)
    }

    /// `caustics(planes, shafts)`: the caustic targets with a receiver in view.
    pub fn caustics(&self, planes: &[f32; 24], shafts: bool) -> u32 {
        if shafts {
            return BOTH;
        }
        receivers(planes, &self.bodies, receivers(planes, &self.receivers, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::frustum::extract_frustum_planes_rz;
    use crate::engine::mat4::CameraState;

    #[test]
    fn receivers_by_depth() {
        let cam = CameraState::look_at([0.0, 5.0, 0.0], [0.0, 0.0, -20.0], CameraState::FOV_Y, 16.0 / 9.0, CameraState::NEAR, CameraState::FAR);
        let planes = extract_frustum_planes_rz(&cam.view_proj_reversed_z);
        let shallow = [[-2.0, -1.0, -22.0, 2.0, 0.5, -18.0]];
        let both = [[-2.0, -3.0, -22.0, 2.0, -1.0, -18.0]];
        let deep = [[-2.0, -9.0, -22.0, 2.0, -6.0, -18.0]];
        let behind = [[-2.0, -9.0, 18.0, 2.0, 0.0, 22.0]];
        assert_eq!(receivers(&planes, &shallow, 0), SHALLOW);
        assert_eq!(receivers(&planes, &both, 0), BOTH);
        assert_eq!(receivers(&planes, &deep, 0), DEEP);
        assert_eq!(receivers(&planes, &behind, 0), 0);
        assert!(!reflected(&planes, &deep));
        assert!(reflected(&planes, &[[-2.0, -1.0, -22.0, 2.0, 3.0, -18.0]]));
    }
}
