// SPDX-License-Identifier: MPL-2.0
//! Individual sawn planks on two stringers. Water triangles are tagged
//! separately for the film renderer's moving surface and spray passes.
use super::*;

/// Basin in the outside of the left switchback. Tie the lip to the
/// surveyed crossing instead of the ambient hillside behind the water.
pub(super) const FALL_STATION: f32 = 560.;
pub(super) const FALL_SETBACK: f32 = 3.6;
pub(super) const POOL_Y: f32 = -117.16;

impl World {
    pub(super) fn crossings(&self, mesh: &mut Mesh) {
        let wet = matches!(self.route, Route::Ravine);
        if let Some((start, len)) = self.data.deck {
            let mut rng = self.data.rng(start as i32, 73);
            let count = (len / 0.17).round() as usize;
            let step = len / count as f32;
            let timber = if wet {
                Vec3::new(0.32, 0.26, 0.19)
            } else {
                Vec3::new(0.51, 0.38, 0.25)
            };
            let mat = if wet { 12. } else { 6. };
            let frame = self.sample(start);
            let dir = frame.tangent;
            let right = dir.cross(Vec3::Y).normalize();
            for i in 0..count {
                let a = start + i as f32 * step;
                let b = a + step;
                let start = self.sample(a + 0.004).position;
                let end = self.sample(b - 0.004).position;
                let left = right * rng.range_f32(-0.445, -0.398);
                let edge = right * rng.range_f32(0.398, 0.445);
                board(
                    mesh,
                    [start + left, start + edge, end + edge, end + left],
                    rng.range_f32(0.076, 0.094),
                    timber * rng.range_f32(0.82, 1.18),
                    mat,
                );
                for side in [-0.27, 0.27] {
                    let d = right * side - Vec3::Y * 0.076;
                    let w = right * 0.055;
                    board(
                        mesh,
                        [
                            start + d - w - dir * 0.005,
                            start + d + w - dir * 0.005,
                            end + d + w + dir * 0.005,
                            end + d - w + dir * 0.005,
                        ],
                        0.164,
                        timber * 0.64,
                        mat,
                    );
                }
            }
        }
        if !wet {
            return;
        }
        // The rill is 6 cm above the wheel line. Blend back to the banks
        // along each edge so no vertical free-water edge faces the lens.
        for i in 0..=48 {
            let side = i as f32 / 6. - 4.;
            for j in 0..=16 {
                let along = j as f32 * 0.118 - 0.944;
                let (p, t) = self.plan(390. + along);
                let mut p = p + t.cross(Vec3::Y) * side;
                p.y = -75.94 + side * 0.069 + 0.009 * (side * 12. + along * 9.).sin()
                    - 0.19 * ramp(0.64, 0.93, along.abs())
                    - 0.3 * ramp(3.42, 4., side.abs());
                let k = vertex(mesh, p, Vec3::Y, Vec3::new(0.31, 0.48, 0.48), 7.);
                if i > 0 && j > 0 {
                    quad(mesh, k - 18, k - 1, k, k - 17)
                }
            }
        }
        // Separate, broken fans of falling water among the outcrop lobes.
        let mut rng = self.data.rng(560, 74);
        let (at, fwd) = self.plan(FALL_STATION);
        let right = fwd.cross(Vec3::Y);
        let foot = at + right * FALL_SETBACK;
        let base = Vec3::new(foot.x, POOL_Y, foot.z);
        // Submerge the lip of the plunge pool behind the surrounding
        // rocks and the upstream bank. Spray gathers around the impacts.
        for i in 0..=22 {
            for j in 0..=26 {
                let u = i as f32 / 11. - 1.;
                let v = j as f32 / 13. - 1.;
                let mut p = base + right * (u * 1.45 - 0.76) + fwd * v * 1.96;
                let eddy = ground::noise(p.xz() * 4.6);
                p.y += 0.125 + 0.063 * eddy - 0.58 * ramp(0.67, 1., u * u + v * v);
                let k = vertex(
                    mesh,
                    p,
                    Vec3::Y,
                    Vec3::new(0.30, 0.42, 0.39) * (1. + 0.19 * eddy),
                    7. + 0.9 * ramp(0.65, 0.05, (u + 0.19).abs()) * ramp(0.9, 0.50, v.abs()),
                );
                if i > 0 && j > 0 {
                    quad(mesh, k - 28, k - 1, k, k - 27)
                }
            }
        }
        for _ in 0..36 {
            let offset = rng.range_f32(-1.29, 1.29);
            let half = rng.range_f32(0.019, 0.096);
            let reach = rng.range_f32(1.06, 1.44);
            let c = Vec3::new(0.68, 0.82, 0.84) * rng.range_f32(0.76, 1.06);
            let top = base + Vec3::Y * 3.82 + fwd * offset + right * 0.54;
            for i in 0..=11 {
                let t = i as f32 / 11.;
                let p = top - Vec3::Y * t * t * 4.27 - right * (reach * t.sqrt() + 0.26)
                    + fwd * rng.range_f32(-0.032, 0.032);
                let width = fwd * half * (1. + 0.6 * t);
                let k = vertex(mesh, p - width, -right, c, 8. + t * 0.9);
                vertex(mesh, p + width, -right, c, 8. + t * 0.9);
                if i > 0 {
                    quad(mesh, k - 2, k - 1, k + 1, k)
                }
            }
        }
    }
}

fn board(mesh: &mut Mesh, top: [Vec3; 4], depth: f32, tint: Vec3, material: f32) {
    let dip = Vec3::Y * depth;
    let mut face = |points: [Vec3; 4], c: Vec3| {
        let n = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize_or(Vec3::Y);
        let [a, b, c, d] = points.map(|p| vertex(mesh, p, n, c, material));
        quad(mesh, a, b, c, d);
    };
    face(top, tint);
    for i in 0..4 {
        let a = top[i];
        let b = top[(i + 1) % 4];
        face([a, a - dip, b - dip, b], tint * 0.66);
    }
    let [a, b, c, d] = top.map(|p| p - dip);
    face([a, d, c, b], tint * 0.41);
}
