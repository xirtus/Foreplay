//! Rigid procedural loft through measured bone cross-sections.
//! Curve tangents and a reference plane orient the section rings, in the
//! manner of Houdini Sweep. Each bone has its own caps and no skin blending.

use crate::flesh::Body;
use bevy_math::{Vec2, Vec3};

pub(super) struct Section {
    pub center: Vec3,
    pub radii: Vec2,
}

/// Add a closed profile with round section rings. The first and last sections
/// are the endpoints (zero-radius caps). Every point follows one rig joint.
pub(super) fn loft(
    body: &mut Body,
    sections: &[Section],
    across: Vec3,
    joint: usize,
    unit: f32,
    seed: u64,
) {
    const SIDES: usize = 16;
    const STEPS: usize = 3;
    let last = sections.len() - 1;
    let tangent = |i: usize| {
        (sections[(i + 1).min(last)].center - sections[i.saturating_sub(1)].center).normalize()
    };
    let vertex = |p, n| super::bone_vertex(p, n, joint, unit, seed);
    let first = body.vertices.len() as u32;
    body.vertices.push(vertex(sections[0].center, -tangent(0)));
    for i in 1..last * STEPS {
        let k = i / STEPS;
        let u = (i % STEPS) as f32 / STEPS as f32;
        let a = &sections[k];
        let b = &sections[k + 1];
        let span = a.center.distance(b.center);
        let da = tangent(k) * span;
        let db = tangent(k + 1) * span;
        let u2 = u * u;
        let u3 = u * u2;
        let p = a.center * (2.0 * u3 - 3.0 * u2 + 1.0)
            + da * (u3 - 2.0 * u2 + u)
            + b.center * (3.0 * u2 - 2.0 * u3)
            + db * (u3 - u2);
        let along = (a.center * (6.0 * u2 - 6.0 * u)
            + da * (3.0 * u2 - 4.0 * u + 1.0)
            + b.center * (6.0 * u - 6.0 * u2)
            + db * (3.0 * u2 - 2.0 * u))
            .normalize();
        let x = across
            .reject_from_normalized(along)
            .normalize_or(along.any_orthonormal_vector());
        let y = along.cross(x);
        let radii = a.radii.lerp(b.radii, u);
        for j in 0..SIDES {
            let (s, c) = (std::f32::consts::TAU * j as f32 / SIDES as f32).sin_cos();
            let point = p + x * (radii.x * c) + y * (radii.y * s);
            let n = (x * (radii.y * c) + y * (radii.x * s)).normalize();
            body.vertices.push(vertex(point, n));
        }
    }
    let end = body.vertices.len() as u32;
    body.vertices
        .push(vertex(sections[last].center, tangent(last)));
    let rings = last * STEPS - 1;
    let at = |i: usize, j: usize| first + 1 + (i * SIDES + j % SIDES) as u32;
    for j in 0..SIDES {
        body.indices.extend([first, at(0, j + 1), at(0, j)]);
        for i in 0..rings - 1 {
            let (a, b) = (at(i, j), at(i, j + 1));
            let (c, d) = (at(i + 1, j), at(i + 1, j + 1));
            body.indices.extend([a, b, c, b, d, c]);
        }
        body.indices
            .extend([end, at(rings - 1, j), at(rings - 1, j + 1)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn rings_and_caps_form_one_closed_rigid_bone() {
        let sections = [
            Section {
                center: Vec3::ZERO,
                radii: Vec2::ZERO,
            },
            Section {
                center: Vec3::new(0.02, 0.0, 0.22),
                radii: Vec2::new(0.051, 0.027),
            },
            Section {
                center: Vec3::new(0.08, 0.0, 0.50),
                radii: Vec2::new(0.022, 0.018),
            },
            Section {
                center: Vec3::new(0.09, 0.0, 0.62),
                radii: Vec2::ZERO,
            },
        ];
        let mut mesh = Body::default();
        loft(&mut mesh, &sections, Vec3::X, 2, 1.0, 3);
        let mut edges = BTreeMap::new();
        let mut volume = 0.0;
        for tri in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[i as usize].pos);
            assert!((b - a).cross(c - a).length_squared() > 0.0);
            volume += a.dot(b.cross(c)) / 6.0;
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0_i32) += if a < b { 1 } else { -1 };
            }
        }
        assert!(volume > 0.0);
        assert!(edges.values().all(|&v| v == 0));
        assert!(
            mesh.vertices
                .iter()
                .all(|v| v.normal.is_finite() && v.bones[0] == 2)
        );
    }
}

/// A sampled bone field in a landmark frame, with length given in joint spans.
/// Data has literal or repeated runs of one-byte distances. Each distance is
/// offset by 128 and quantized in 1/24 of a sample interval.
pub(super) struct Field {
    pub size: [usize; 3],
    pub origin: [i32; 3],
    pub per_span: f32,
    pub data: &'static [u8],
}

pub(super) struct Surface {
    vertices: Vec<(Vec3, Vec3)>,
    indices: Vec<u32>,
}

impl Field {
    pub(super) fn surface(&self) -> Surface {
        let expected = self.size.iter().product();
        let mut distances = Vec::with_capacity(expected);
        let mut data = self.data;
        // Center the isovalue between quantization bins. An exactly zero
        // grid corner can collapse adjacent surface-net triangles onto it.
        let distance = |byte| (f32::from(byte) - 128.5) / 24.0;
        while let Some((&head, rest)) = data.split_first() {
            let count = usize::from(head & 0x7f) + 1;
            if head & 0x80 == 0 {
                let (values, next) = rest.split_at(count);
                distances.extend(values.iter().copied().map(distance));
                data = next;
            } else {
                let (&value, next) = rest.split_first().expect("run has a distance");
                distances.extend(std::iter::repeat_n(distance(value), count));
                data = next;
            }
        }
        assert_eq!(distances.len(), expected, "bone field dimensions");
        let low = Vec3::from_array(self.origin.map(|i| i as f32));
        let [nx, ny, nz] = self.size;
        let sample = |at: Vec3| {
            let p = (at * self.per_span - low).clamp(
                Vec3::ZERO,
                Vec3::new(nx as f32 - 1.01, ny as f32 - 1.01, nz as f32 - 1.01),
            );
            let corner = p.floor();
            let [x, y, z] = corner.as_uvec3().to_array().map(|a| a as usize);
            let t = p - corner;
            let row = |j, k| {
                let i = x + nx * (j + ny * k);
                distances[i] + (distances[i + 1] - distances[i]) * t.x
            };
            let a = row(y, z) + (row(y + 1, z) - row(y, z)) * t.y;
            let b = row(y, z + 1) + (row(y + 1, z + 1) - row(y, z + 1)) * t.y;
            a + (b - a) * t.z
        };
        let step = self.per_span.recip();
        let grid = crate::flesh::Net::of(self.size, low * step, step, distances.clone());
        let (points, indices) = grid.skin();
        let vertices = points
            .into_iter()
            .map(|p| {
                let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|dir| {
                    let d = dir * (0.85 * step);
                    sample(p + d) - sample(p - d)
                });
                (p, Vec3::new(x, y, z))
            })
            .collect();
        Surface { vertices, indices }
    }
}

pub(super) struct Mount {
    pub joint: usize,
    pub first: Vec3,
    pub last: Vec3,
    pub cranial: Vec3,
    pub breadth: Vec2,
    /// Corrects anatomical handedness when using the left specimen's field.
    pub mirrored: bool,
}

impl Surface {
    pub(super) fn attach(&self, body: &mut Body, mount: Mount, unit: f32, seed: u64) {
        let length = mount.first.distance(mount.last);
        let u = (mount.last - mount.first) / length;
        let c = mount.cranial.reject_from_normalized(u).normalize();
        let l = u.cross(c) * if mount.mirrored { -1.0 } else { 1.0 };
        let width = Vec3::new(1.0, mount.breadth.x, mount.breadth.y);
        let transform = |p: Vec3| u * p.x + c * p.y + l * p.z;
        let first = body.vertices.len() as u32;
        body.vertices.extend(self.vertices.iter().map(|&(p, n)| {
            super::bone_vertex(
                mount.first + transform(p * width) * length,
                transform(n / width),
                mount.joint,
                unit,
                seed,
            )
        }));
        for tri in self.indices.chunks_exact(3) {
            let mut indices = [tri[0], tri[1], tri[2]].map(|i| first + i);
            if mount.mirrored {
                indices.swap(1, 2);
            }
            body.indices.extend(indices);
        }
    }
}
