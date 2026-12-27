//! Shaped stone, millwork, and glazing used by the authored room layouts.

use super::{Builder, metal, stone, wood};
use crate::mesh::{Paint, mat};
use bevy_math::{Mat4, Vec2, Vec3};
use std::f32::consts::PI;

impl Builder {
    /// Rounded millwork and upholstery. The planar face transitions into smooth
    /// normals on the radius, preserving the highlight of a worked edge.
    pub(super) fn rounded(&mut self, lo: Vec3, hi: Vec3, radius: f32, paint: Paint) {
        let half = (hi - lo) * 0.5;
        let radius = radius.min(half.min_element() * 0.98);
        let core = half - Vec3::splat(radius);
        let center = self.origin + (hi + lo) * 0.5;
        for (normal, u, v) in [
            (Vec3::X, Vec3::Y, Vec3::Z),
            (-Vec3::X, Vec3::Z, Vec3::Y),
            (Vec3::Y, Vec3::Z, Vec3::X),
            (-Vec3::Y, Vec3::X, Vec3::Z),
            (Vec3::Z, Vec3::X, Vec3::Y),
            (-Vec3::Z, Vec3::Y, Vec3::X),
        ] {
            let span = |axis: Vec3| {
                let outer = half.dot(axis);
                let inner = core.dot(axis);
                [
                    -outer,
                    -inner - radius * 0.50,
                    -inner,
                    inner,
                    inner + radius * 0.50,
                    outer,
                ]
            };
            let base = self.mesh.vertices.len() as u32;
            let depth = half.dot(normal.abs());
            for along_v in span(v) {
                for along_u in span(u) {
                    let unrounded = normal * depth + u * along_u + v * along_v;
                    let closest = unrounded.clamp(-core, core);
                    let n = (unrounded - closest).normalize();
                    self.mesh.vertex(
                        center + closest + n * radius,
                        n,
                        Vec2::new(along_u, along_v),
                        &paint,
                    );
                }
            }
            for row in 0..5 {
                for col in 0..5 {
                    let a = base + row * 6 + col;
                    self.mesh.quad_idx(a, a + 1, a + 7, a + 6);
                }
            }
        }
    }

    /// A shaped in-plane four-sided block with visible reveals on both faces.
    pub(super) fn stone_block(&mut self, face: [Vec2; 4], near: f32, far: f32, paint: Paint) {
        let p = |point: Vec2, z| self.origin + Vec3::new(point.x, point.y, z);
        self.mesh.quad_metric(face.map(|c| p(c, far)), &paint);
        let [a, b, c, d] = face;
        self.mesh
            .quad_metric([p(d, near), p(c, near), p(b, near), p(a, near)], &paint);
        for (a, b) in [(a, b), (b, c), (c, d), (d, a)] {
            self.mesh
                .quad_metric([p(a, near), p(b, near), p(b, far), p(a, far)], &paint);
        }
    }

    pub(super) fn arch(&mut self, x: f32, z: f32, half: f32, spring: f32, rise: f32, band: f32) {
        let near = z - 0.17;
        let far = z + 0.17;
        for side in [-1.0, 1.0] {
            let edge = x + side * half;
            let low_x = edge.min(edge + side * band);
            let high_x = edge.max(edge + side * band);
            for course in 0..6 {
                let y = spring * course as f32 / 6.0;
                let joint = spring * (course + 1) as f32 / 6.0 - 0.006;
                self.rounded(
                    Vec3::new(low_x, y, near),
                    Vec3::new(high_x, joint, far),
                    0.018,
                    stone([
                        0.58 + 0.035 * course as f32,
                        0.54 + 0.032 * course as f32,
                        0.47 + 0.027 * course as f32,
                    ]),
                );
            }
        }
        let count = 15;
        for index in 0..count {
            let a = PI * index as f32 / count as f32 + 0.006;
            let b = PI * (index + 1) as f32 / count as f32 - 0.006;
            let key = if index == count / 2 { 0.045 } else { 0.0 };
            let inner = |t: f32| Vec2::new(x + half * t.cos(), spring + rise * t.sin());
            let outer = |t: f32| {
                Vec2::new(
                    x + (half + band) * t.cos(),
                    spring + (rise + band + key) * t.sin(),
                )
            };
            let bevel = |t: f32, depth: f32| outer(t).lerp(inner(t), depth);
            let dark = 0.88 + 0.08 * (index as f32 * 8.4).sin();
            let stone = stone([0.74 * dark, 0.66 * dark, 0.54 * dark]);
            self.stone_block(
                [inner(a), outer(a), outer(b), inner(b)],
                near + 0.012,
                far - 0.012,
                stone,
            );
            self.stone_block(
                [
                    bevel(a, 0.92),
                    bevel(a, 0.08),
                    bevel(b, 0.08),
                    bevel(b, 0.92),
                ],
                near,
                far,
                stone,
            );
        }
    }

    pub(super) fn side_wall(&mut self, sign: f32, finish: Paint, windows: &[f32], modern: bool) {
        let x = sign * (self.dimensions.x * 0.5 - 0.12);
        let half = if modern { 0.98 } else { 0.75 };
        let sill = if modern { 0.98 } else { 1.16 };
        let head = if modern { 4.62 } else { 2.58 };
        let top = self.dimensions.y;
        let mut start = 0.0;
        for &center in windows {
            let a = center - half;
            let b = center + half;
            self.solid(
                Vec3::new(x - 0.12, 0.0, start),
                Vec3::new(x + 0.12, top, a),
                finish,
            );
            self.solid(
                Vec3::new(x - 0.12, 0.0, a),
                Vec3::new(x + 0.12, sill, b),
                finish,
            );
            self.solid(
                Vec3::new(x - 0.12, head, a),
                Vec3::new(x + 0.12, top, b),
                finish,
            );
            self.window(sign, center, sill, head, half, modern);
            start = b;
        }
        self.solid(
            Vec3::new(x - 0.12, 0.0, start),
            Vec3::new(x + 0.12, top, self.dimensions.z),
            finish,
        );
    }

    fn window(&mut self, sign: f32, center: f32, bottom: f32, top: f32, half: f32, modern: bool) {
        let x = sign * (self.dimensions.x * 0.5 - 0.14);
        let panel = |this: &mut Self, inside: f32, depth: f32, y0, y1, z0, z1, paint| {
            let a = x + sign * inside;
            let b = x + sign * (inside + depth);
            this.rounded(
                Vec3::new(a.min(b), y0, z0),
                Vec3::new(a.max(b), y1, z1),
                0.019,
                paint,
            );
        };
        let a = center - half;
        let b = center + half;
        let frame = if modern {
            metal([0.16, 0.19, 0.19])
        } else {
            wood([0.25, 0.34, 0.28])
        };
        let trim = stone([0.68, 0.63, 0.52]);
        let highlight = Paint::new(
            mat::EMISSIVE,
            if modern {
                [0.95, 1.33, 1.63]
            } else {
                [0.63, 0.98, 1.20]
            },
        );
        panel(
            self,
            -0.24,
            0.41,
            bottom - 0.11,
            bottom + 0.035,
            a - 0.13,
            b + 0.13,
            trim,
        );
        panel(
            self,
            -0.145,
            0.37,
            top - 0.035,
            top + 0.105,
            a - 0.09,
            b + 0.09,
            trim,
        );
        for side in [a, b] {
            panel(
                self,
                -0.17,
                0.18,
                bottom,
                top,
                side - 0.055,
                side + 0.055,
                trim,
            );
        }
        for side in [a + 0.045, center, b - 0.045] {
            panel(
                self,
                -0.07,
                0.12,
                bottom + 0.035,
                top - 0.025,
                side - 0.028,
                side + 0.028,
                frame,
            );
        }
        for height in [bottom + 0.095, (top + bottom) * 0.5, top - 0.07] {
            panel(
                self,
                -0.056,
                0.09,
                height - 0.027,
                height + 0.027,
                a,
                b,
                frame,
            );
        }
        // A recessed daylight proxy gives the old walls a legible cool source
        // without claiming these room cells share a surveyed exterior window.
        panel(
            self,
            0.085,
            0.052,
            bottom + 0.028,
            top - 0.028,
            a,
            b,
            highlight,
        );
        if !modern {
            let shutter = Paint::new(mat::LOUVRE, [0.29, 0.39, 0.31]);
            for (z0, z1) in [(a - 0.33, a + 0.14), (b - 0.14, b + 0.33)] {
                panel(
                    self,
                    -0.21,
                    0.073,
                    bottom + 0.065,
                    top - 0.055,
                    z0,
                    z1,
                    shutter,
                );
                for y in [bottom + 0.09, top - 0.088] {
                    panel(
                        self,
                        -0.233,
                        0.043,
                        y - 0.026,
                        y + 0.027,
                        z0 - 0.006,
                        z1 + 0.006,
                        frame,
                    );
                }
            }
        }
        let absolute = self.origin + Vec3::new(x, (top + bottom) * 0.5, center);
        let bounds = Vec3::new(0.072, (top - bottom) * 0.5, half);
        self.glass.cuboid(
            Mat4::from_translation(absolute),
            bounds,
            &Paint::new(mat::GLASS_CLEAR, [0.81, 0.91, 0.93]),
        );
        self.obstacle(
            Vec3::new(x - 0.075, bottom, a),
            Vec3::new(x + 0.075, top, b),
        );
    }
}
