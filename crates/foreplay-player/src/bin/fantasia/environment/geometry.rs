// SPDX-License-Identifier: MPL-2.0

use super::super::Vertex;
use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

pub(super) type Color = Vec3;

pub(super) const fn rgb(r: f32, g: f32, b: f32) -> Color {
    Vec3::new(r, g, b)
}

#[derive(Default)]
pub(super) struct Mesh(pub Vec<Vertex>);

impl Mesh {
    pub fn vertex(&mut self, position: Vec3, normal: Vec3, color: Color) {
        self.0.push(Vertex {
            position: position.to_array(),
            normal: normal.to_array(),
            color: color.to_array(),
            material: 0,
        });
    }

    pub fn set_material(&mut self, start: usize, material: u32) {
        for vertex in &mut self.0[start..] {
            vertex.material = material;
        }
    }

    pub fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: Color) {
        let normal = (b - a).cross(c - a).normalize_or_zero();
        if normal != Vec3::ZERO {
            for point in [a, b, c] {
                self.vertex(point, normal, color);
            }
        }
    }

    pub fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: Color) {
        self.tri(a, b, c, color);
        self.tri(a, c, d, color);
    }

    pub fn cuboid(&mut self, center: Vec3, half: Vec3, color: Color) {
        self.oriented_box(
            center,
            [Vec3::X * half.x, Vec3::Y * half.y, Vec3::Z * half.z],
            color,
        );
    }

    pub fn oriented_box(&mut self, center: Vec3, axes: [Vec3; 3], color: Color) {
        for i in 0..3 {
            let u = axes[(i + 1) % 3];
            let v = axes[(i + 2) % 3];
            let hi = center + axes[i];
            let lo = center - axes[i];
            self.quad(hi - u - v, hi + u - v, hi + u + v, hi - u + v, color);
            self.quad(lo - u - v, lo - u + v, lo + u + v, lo + u - v, color);
        }
    }

    pub fn beam(&mut self, a: Vec3, b: Vec3, width: f32, color: Color) {
        let axis = (b - a).normalize_or(Vec3::Y);
        let across = Vec3::Z.cross(axis).normalize_or(Vec3::X);
        let side = axis.cross(across).normalize_or(Vec3::Z);
        self.oriented_box(
            (a + b) * 0.5,
            [across * width, side * width, (b - a) * 0.5],
            color,
        );
    }

    // A closed ring of the same transported cross sections serves bark, rope,
    // vines, and support joints. The radius callback changes only the surface.
    pub fn tube(
        &mut self,
        points: &[Vec3],
        sides: usize,
        mut profile: impl FnMut(usize, f32) -> (f32, Color),
    ) {
        let mut across = Vec3::ZERO;
        let mut rings = Vec::with_capacity(points.len() * sides);
        for (row, &point) in points.iter().enumerate() {
            let before = points[row.saturating_sub(1)];
            let after = points[(row + 1).min(points.len() - 1)];
            let axis = (after - before).normalize_or(Vec3::Y);
            across = (across - axis * across.dot(axis)).normalize_or(axis.any_orthonormal_vector());
            let other = axis.cross(across);
            for side in 0..sides {
                let angle = side as f32 / sides as f32 * TAU;
                let (radius, color) = profile(row, angle);
                let normal = across * angle.cos() + other * angle.sin();
                rings.push((point + normal * radius, normal, color));
            }
        }
        for row in 1..points.len() {
            for side in 0..sides {
                let next = (side + 1) % sides;
                let a = (row - 1) * sides + side;
                let b = (row - 1) * sides + next;
                let c = row * sides + next;
                let d = row * sides + side;
                for ix in [a, b, d, b, c, d] {
                    let (position, normal, color) = rings[ix];
                    self.vertex(position, normal, color);
                }
            }
        }
    }

    pub fn link(&mut self, a: Vec3, b: Vec3, width: f32, color: Color, sides: usize) {
        self.tube(&[a, b], sides, |_, _| (width, color));
    }

    /// One weathered, hewn deck surface. The swept shoulders turn down below
    /// the walk plane without changing the location of the clear approach.
    pub fn hewn_deck(&mut self, from: Vec3, to: Vec3, width: f32, depth: f32, color: Color) {
        let start = self.0.len();
        let across = Vec3::Y.cross(to - from).normalize_or(Vec3::X);
        let section = [
            (-0.91, -1.0),
            (-0.98, -0.53),
            (-1.0, -0.19),
            (-0.94, -0.04),
            (-0.65, 0.0),
            (0.0, 0.0),
            (0.65, 0.0),
            (0.94, -0.04),
            (1.0, -0.19),
            (0.98, -0.53),
            (0.91, -1.0),
        ];
        let profile = |t: f32, cross: f32, y: f32| {
            let center = from.lerp(to, t);
            let grain = (t * 12.7 + cross * 1.8).sin() * (PI * t).sin().max(0.0) * 0.023;
            center
                + across * (cross * width + grain * cross.powi(5))
                + Vec3::Y * (y * depth + grain * 0.22)
        };
        let sections = ((to - from).length() * 1.4).ceil().clamp(2.0, 12.0) as usize;
        for i in 0..sections {
            let a = i as f32 / sections as f32;
            let b = (i + 1) as f32 / sections as f32;
            for pair in section.windows(2) {
                let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
                let shade = color * (0.87 + 0.13 * ((y0 + y1) * 0.5 + 1.0));
                self.quad(
                    profile(a, x0, y0),
                    profile(b, x0, y0),
                    profile(b, x1, y1),
                    profile(a, x1, y1),
                    shade,
                );
            }
        }
        for t in [0.0, 1.0] {
            let center = from.lerp(to, t) - Vec3::Y * depth * 0.51;
            for pair in section.windows(2) {
                let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
                let a = profile(t, x0, y0);
                let b = profile(t, x1, y1);
                let tint = color * (0.68 + 0.12 * x0.abs());
                if t == 0.0 {
                    self.tri(center, b, a, tint);
                } else {
                    self.tri(center, a, b, tint);
                }
            }
        }
        self.set_material(start, 3);
    }

    // Folded leaf with a raised midrib and separate upper and lower material
    // tones. A narrow outline reads at distance without transparent geometry.
    pub fn leaf(&mut self, root: Vec3, tip: Vec3, width: f32, color: Color) {
        let delta = tip - root;
        let side = delta.cross(Vec3::Y).normalize_or(Vec3::X) * width;
        let mid = root + delta * 0.50;
        let spine = mid + Vec3::Y * width * 0.24;
        self.tri(root, spine, mid - side, color * 0.76);
        self.tri(root, mid + side, spine, color);
        self.tri(mid - side, spine, tip, color * 0.84);
        self.tri(spine, mid + side, tip, color * 1.11);
    }
}
