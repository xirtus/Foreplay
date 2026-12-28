// SPDX-License-Identifier: MPL-2.0
//! One-way contact of the V5 surface with the reading room chair's flat seat.
use super::draw::Mesh;
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_motion::control::spring_exact;
use foreplay_polyamour::{READING_ROOM_SEAT_HALF_FLAT_M, READING_ROOM_SEAT_HEIGHT_M};
use serde::Serialize;

pub const SIT_FRAMES: u32 = 240;
pub const SEATED: u32 = 110;
pub const RISE: u32 = 147;
pub const STANDING: u32 = SIT_FRAMES - 1;
pub const THIGH_DEGREES: f32 = -87.0;
pub const SHIN_DEGREES: f32 = 8.0;
// The support skin clearance and edge blend are numerical allowances.
const CLEARANCE: f32 = 0.0005;
const EDGE_ALLOWANCE: f32 = 0.012;
const EDGE_BLEND: f32 = 0.025;
// Approximate soft-tissue response for this demonstration, in seconds/metres.
const SETTLE_TIME_S: f32 = 0.065;
const RELEASE_TIME_S: f32 = 0.115;
const SPREAD_BAND_M: f32 = 0.095;
const LATERAL_GAIN: f32 = 0.30;
const MAX_LATERAL_M: f32 = 0.020;
// Limits for the supported articulated pose. These are showcase tuning,
// rather than measured stiffness or a force calibration.
const FULL_SUPPORT_DEPTH_M: f32 = 0.025;
const PELVIS_HALFLIFE_S: f32 = 0.17;
const SEATED_POSTERIOR_PITCH_DEG: f32 = -3.0;
const SUPPORTED_HIP_SINK_DEG: f32 = -0.24;
const SUPPORTED_SHIN_ADVANCE_DEG: f32 = 0.72;

pub fn supported_angles(relaxation: f32) -> (f32, f32, f32) {
    (
        THIGH_DEGREES + SUPPORTED_HIP_SINK_DEG * relaxation,
        SHIN_DEGREES + SUPPORTED_SHIN_ADVANCE_DEG * relaxation,
        SEATED_POSTERIOR_PITCH_DEG * relaxation,
    )
}

pub fn depth(frame: u32) -> f32 {
    let descent = frame.saturating_sub(20) as f32 / 68.0;
    let ascent = frame.saturating_sub(118) as f32 / 66.0;
    descent.min(1.0) * (1.0 - ascent.min(1.0))
}

pub fn trunk_degrees(eased_depth: f32) -> f32 {
    11.0 * eased_depth + 20.0 * (std::f32::consts::PI * eased_depth).sin()
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct ContactMetrics {
    pub skin_penetration_mm: f32,
    pub skin_projected_area_cm2: f32,
    pub muscle_penetration_mm: Option<f32>,
    pub bone_penetration_mm: Option<f32>,
    pub lateral_displacement_mm: f32,
    pub central_slice_width_cm: Option<f32>,
    pub pelvis_pitch_degrees: f32,
    pub pelvis_vertical_shift_mm: f32,
    pub pelvis_forward_shift_mm: f32,
}

pub struct Seat {
    pub origin: Vec3,
    pub top: f32,
    half: f32,
    load: [f32; 2],
    lateral: f32,
    relaxation: f32,
    relax_speed: f32,
}

impl Seat {
    pub fn new(ground: f32, center_z: f32) -> Self {
        Self {
            origin: Vec3::new(0.0, ground, center_z),
            top: ground + READING_ROOM_SEAT_HEIGHT_M as f32,
            half: READING_ROOM_SEAT_HALF_FLAT_M as f32,
            load: [0.0; 2],
            lateral: 0.0,
            relaxation: 0.0,
            relax_speed: 0.0,
        }
    }

    pub fn relaxation(&self) -> f32 {
        self.relaxation
    }

    fn edge_distance(&self, point: Vec3) -> f32 {
        let delta = (point - self.origin).xz().abs();
        delta.max_element() - self.half
    }

    pub fn advance(&mut self, mesh: &Mesh, dt: f32, enabled: bool) {
        self.lateral = 0.0;
        if !enabled {
            self.load = [0.0; 2];
            self.relaxation = 0.0;
            self.relax_speed = 0.0;
            return;
        }
        let mut target = [0.0_f32; 2];
        for vertex in &mesh.vertices {
            let point = Vec3::from_array(vertex.pos);
            if self.edge_distance(point) <= 0.0 {
                let side = usize::from(point.x < self.origin.x);
                target[side] = target[side].max(self.top - point.y);
            }
        }
        for (load, target) in self.load.iter_mut().zip(target) {
            let time = if target > *load {
                SETTLE_TIME_S
            } else {
                RELEASE_TIME_S
            };
            *load += (target - *load) * (1.0 - (-dt / time).exp());
        }
        // The raw overlap of the two support patches drives the motion spring.
        // Foot constraints still own stance.
        let support = (0.5 * (target[0] + target[1]) / FULL_SUPPORT_DEPTH_M).clamp(0.0, 1.0);
        spring_exact(
            &mut self.relaxation,
            &mut self.relax_speed,
            support,
            PELVIS_HALFLIFE_S,
            dt,
        );
        self.relaxation = self.relaxation.clamp(0.0, 1.0);
    }

    /// Compress the supported surface and redistribute some of the deflection sideways.
    /// The bone transforms are identical on both sides of the comparison.
    pub fn deform(&mut self, mesh: &mut Mesh, skin: bool) {
        let thickness = if skin { 1.0 } else { 0.35 };
        let mut changed = false;
        for v in &mut mesh.vertices {
            let mut p = Vec3::from_array(v.pos);
            let original = p;
            let edge = self.edge_distance(p);
            if edge > EDGE_ALLOWANCE + EDGE_BLEND || p.y > self.top + SPREAD_BAND_M {
                continue;
            }
            let edge_weight = 1.0 - smooth((edge - EDGE_ALLOWANCE) / EDGE_BLEND);
            let band = 1.0 - smooth((p.y - self.top).abs() / SPREAD_BAND_M);
            let side = (p.x - self.origin.x) / 0.065;
            let load = self.load[usize::from(side < 0.0)];
            p.x += side.tanh()
                * (LATERAL_GAIN * load).min(MAX_LATERAL_M)
                * edge_weight
                * band
                * thickness;
            // Use the original footprint as well so material cannot escape the
            // constraint on the frame it is displaced outward.
            let support =
                1.0 - smooth((edge.min(self.edge_distance(p)) - EDGE_ALLOWANCE) / EDGE_BLEND);
            p.y += (self.top + CLEARANCE - p.y).max(0.0) * support;
            changed |= p != original;
            if skin {
                self.lateral = self.lateral.max((p.x - original.x).abs());
            }
            v.pos = p.to_array();
        }
        // A triangle can cross the chair even if all its corners are outside
        // the footprint. Constrain the remaining edge-crossing triangles.
        for triangle in mesh.indices.chunks_exact(3) {
            let ids = [triangle[0], triangle[1], triangle[2]].map(|i| i as usize);
            let points = ids.map(|i| Vec3::from_array(mesh.vertices[i].pos));
            if let Some((polygon, n)) = self.clip_to_top(points, self.top)
                && polygon[..n].iter().any(|point| point.y < self.top)
            {
                for i in ids {
                    let y = &mut mesh.vertices[i].pos[1];
                    *y = y.max(self.top + CLEARANCE);
                }
                changed = true;
            }
        }
        if changed {
            mesh.refresh_normals_near(self.top, SPREAD_BAND_M);
        }
    }

    fn clip_to_top(&self, [a, b, c]: [Vec3; 3], limit_y: f32) -> Option<([Vec3; 8], usize)> {
        let lower = self.origin.xz() - Vec2::splat(self.half);
        let upper = self.origin.xz() + Vec2::splat(self.half);
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        if lo.y > limit_y || lo.x > upper.x || hi.x < lower.x || lo.z > upper.y || hi.z < lower.y {
            return None;
        }
        let mut poly = [Vec3::ZERO; 8];
        poly[..3].copy_from_slice(&[a, b, c]);
        let n = clip(&mut poly, 3, |p| p.x - lower.x);
        let n = clip(&mut poly, n, |p| upper.x - p.x);
        let n = clip(&mut poly, n, |p| p.z - lower.y);
        let n = clip(&mut poly, n, |p| upper.y - p.z);
        Some((poly, n))
    }

    pub fn measure(&self, mesh: &Mesh) -> (f32, f32) {
        let mut depth = 0.0_f32;
        let mut area = 0.0_f32;
        for tri in mesh.indices.chunks_exact(3) {
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|i| Vec3::from_array(mesh.vertices[i as usize].pos));
            let Some((mut poly, n)) = self.clip_to_top([a, b, c], self.top + 0.002) else {
                continue;
            };
            for p in &poly[..n] {
                depth = depth.max(self.top - p.y);
            }
            if (b - a).cross(c - a).y < 0.0 {
                let n = clip(&mut poly, n, |p| self.top + 0.002 - p.y);
                for i in 1..n.saturating_sub(1) {
                    area += 0.5 * (poly[i] - poly[0]).cross(poly[i + 1] - poly[0]).y.abs();
                }
            }
        }
        (depth * 1000.0, area * 10_000.0)
    }

    pub fn skin_metrics(&self, mesh: &Mesh) -> ContactMetrics {
        let (skin_penetration_mm, skin_projected_area_cm2) = self.measure(mesh);
        let mut left = f32::INFINITY;
        let mut right = f32::NEG_INFINITY;
        for vertex in &mesh.vertices {
            let [x, y, z] = vertex.pos;
            if (z - self.origin.z).abs() <= 0.025 && (y - self.top - 0.035).abs() <= 0.010 {
                left = left.min(x);
                right = right.max(x);
            }
        }
        ContactMetrics {
            skin_penetration_mm,
            skin_projected_area_cm2,
            lateral_displacement_mm: self.lateral * 1000.0,
            central_slice_width_cm: (right >= left).then_some((right - left) * 100.0),
            ..Default::default()
        }
    }
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Clip a convex polygon to the nonnegative half-space.
fn clip(poly: &mut [Vec3; 8], len: usize, signed: impl Fn(Vec3) -> f32) -> usize {
    if len == 0 {
        return 0;
    }
    let original = *poly;
    let mut written = 0;
    let mut a = original[len - 1];
    let mut da = signed(a);
    for &b in &original[..len] {
        let db = signed(b);
        if (da >= 0.0) != (db >= 0.0) {
            poly[written] = a.lerp(b, da / (da - db));
            written += 1;
        }
        if db >= 0.0 {
            poly[written] = b;
            written += 1;
        }
        a = b;
        da = db;
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::Vertex;

    #[test]
    fn finite_seat_measures_an_intersecting_triangle_and_excludes_outside_geometry() {
        let mut seat = Seat::new(0.0, 0.0);
        let mut mesh = Mesh::empty();
        mesh.push(
            [
                [-0.4, seat.top - 0.02, -0.4],
                [0.4, seat.top - 0.02, -0.4],
                [0.0, seat.top - 0.02, 0.4],
            ]
            .map(|pos| Vertex::new(pos, [1.0; 3], 1.0)),
            &[[0, 1, 2]],
        );
        assert!((seat.measure(&mesh).0 - 20.0).abs() < 0.001);
        seat.deform(&mut mesh, true);
        assert_eq!(seat.measure(&mesh).0, 0.0);
        for p in &mut mesh.vertices {
            p.pos[0] += 2.0;
            p.pos[1] -= 0.025;
        }
        assert_eq!(seat.measure(&mesh), (0.0, 0.0));
    }

    #[test]
    fn surface_contact_removes_penetration_and_releases_after_standing() {
        let mut seat = Seat::new(0.0, 0.0);
        let mut mesh = Mesh::empty();
        mesh.push(
            [
                [0.08, seat.top - 0.025, -0.08],
                [0.13, seat.top - 0.02, 0.08],
                [0.05, seat.top - 0.02, 0.08],
            ]
            .map(|pos| Vertex::new(pos, [1.0; 3], 1.0)),
            &[[0, 1, 2]],
        );
        let original = mesh.vertices[0].pos;
        seat.advance(&mesh, 1.0 / 60.0, false);
        assert_eq!(mesh.vertices[0].pos, original);
        seat.advance(&mesh, 1.0 / 60.0, true);
        assert!(seat.relaxation() > 0.0);
        seat.deform(&mut mesh, true);
        assert_eq!(seat.measure(&mesh).0, 0.0);
        assert!(mesh.vertices[0].pos[0] > original[0]);
        for vertex in &mut mesh.vertices {
            vertex.pos[1] += 0.5;
        }
        for _ in 0..90 {
            seat.advance(&mesh, 1.0 / 60.0, true);
        }
        assert!(seat.load.iter().all(|load| *load < 0.000001));
        assert!(seat.relaxation() < 0.001);
    }
}
