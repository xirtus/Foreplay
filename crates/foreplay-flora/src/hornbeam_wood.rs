// SPDX-License-Identifier: MPL-2.0
//! Swept wood with indexed junction patches and a continuous bark chart.

use std::f32::consts::TAU;

use bevy_math::Vec3;
use parry3d::{math::Vector, transformation::try_convex_hull};

use super::HornbeamWindBinding;
use crate::grow::{WoodKnot, carry_normal, wood_span};

#[derive(Clone, Copy, Debug)]
pub(crate) struct WoodVertex {
    pub point: Vec3,
    pub normal: Vec3,
    pub grain: Vec3,
    pub uv: [f32; 2],
    pub age: f32,
    pub collar: f32,
    pub wind: HornbeamWindBinding,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct WoodSkin {
    pub vertices: Vec<WoodVertex>,
    pub indices: Vec<u32>,
    pub forks: usize,
    wind_ranges: Vec<[f32; 2]>,
}

#[derive(Clone, Copy)]
struct Center {
    point: Vec3,
    tangent: Vec3,
    side: Vec3,
    radius: f32,
    station: f32,
    collar: f32,
    wind: HornbeamWindBinding,
}

struct Ring {
    center: Center,
    first: u32,
    sides: u32,
}

impl Ring {
    fn index(&self, side: u32) -> u32 {
        self.first + side % self.sides
    }
}

struct Support {
    from: usize,
    to: usize,
    axis: Vec3,
    length: f32,
    rings: [Option<Ring>; 2],
}

impl WoodSkin {
    pub(crate) fn build(knots: &[WoodKnot]) -> Option<Self> {
        let mut joints = vec![Vec::<(usize, usize)>::new(); knots.len()];
        let mut spans = Vec::with_capacity(knots.len());
        let mut stations = vec![0.0; knots.len()];
        for (to, knot) in knots.iter().enumerate() {
            if let Some(from) = knot.parent {
                let offset = knot.point - knots[from].point;
                let length = offset.length();
                if length < 1.0e-5 {
                    return None;
                }
                stations[to] = stations[from] + length;
                joints[from].push((spans.len(), 0));
                joints[to].push((spans.len(), 1));
                spans.push(Support {
                    from,
                    to,
                    axis: offset / length,
                    length,
                    rings: [None, None],
                });
            }
        }
        let mut skin = Self {
            wind_ranges: vec![[0.0, 1.0]; knots.len()],
            ..Self::default()
        };
        let mut frames = Vec::<(Vec3, Vec3)>::with_capacity(knots.len());
        for (i, (knot, incident)) in knots.iter().zip(joints).enumerate() {
            let incoming = incident
                .iter()
                .find(|&&(_, end)| end == 1)
                .map(|&(span, _)| spans[span].axis);
            let leader = incident
                .iter()
                .filter(|&&(_, end)| end == 0)
                .max_by(|&&(a, _), &&(b, _)| {
                    knots[spans[a].to]
                        .radius
                        .total_cmp(&knots[spans[b].to].radius)
                })
                .map(|&(span, _)| spans[span].axis);
            let tangent = match (incoming, leader) {
                (Some(a), Some(b)) => (a + b).normalize_or(a),
                (Some(axis), None) | (None, Some(axis)) => axis,
                (None, None) => Vec3::Y,
            };
            let side = knot.parent.map_or_else(
                || tangent.any_orthonormal_vector(),
                |p| carry_normal(frames[p].0, tangent, frames[p].1),
            );
            frames.push((tangent, side));
            if incident.is_empty() {
                continue;
            }
            let center = Center {
                point: knot.point,
                tangent,
                side,
                radius: knot.radius,
                station: stations[i],
                collar: 0.0,
                wind: HornbeamWindBinding::joint(i),
            };
            if incident.len() <= 2 {
                let ring = skin.ring(center);
                for &(span, end) in &incident {
                    spans[span].rings[end] = Some(Ring { ..ring });
                }
                if incident.len() == 1 {
                    skin.cap(&ring, incident[0].1 == 1);
                }
                continue;
            }
            let mut directions: Vec<_> = incident
                .iter()
                .map(|&(span, end)| spans[span].axis * if end == 0 { 1.0 } else { -1.0 })
                .collect();
            let original_directions = directions.clone();
            // Separate closely aligned collars in the actual mesh. Using
            // different positions to compute topology can fold the patch
            // when its faces are mapped onto the real rings.
            separate_openings(&mut directions);
            let planes: Vec<_> = incident
                .iter()
                .zip(&original_directions)
                .map(|(&(span, _), &axis)| (axis, spans[span].length * 0.48))
                .collect();
            let mut cuts: Vec<_> = incident
                .iter()
                .zip(&directions)
                .map(|(&(span, _), &direction)| {
                    planes
                        .iter()
                        .filter_map(|&(axis, limit)| {
                            let projection = axis.dot(direction);
                            (projection > 0.01).then(|| limit * 0.84 / projection)
                        })
                        .fold(
                            (1.59 * knot.radius).min(0.42 * spans[span].length),
                            f32::min,
                        )
                })
                .collect();
            for _ in 0..8 {
                for (a, &axis) in directions.iter().enumerate() {
                    for (b, &other) in directions.iter().enumerate() {
                        let alignment = axis.dot(other);
                        if a != b && alignment > 0.15 {
                            cuts[b] = cuts[b].min(cuts[a] / (alignment + 0.075));
                        }
                    }
                }
            }
            let mut openings = Vec::with_capacity(incident.len());
            for (slot, &(span_id, end)) in incident.iter().enumerate() {
                let span = &mut spans[span_id];
                let other = if end == 0 { span.to } else { span.from };
                let radius = if end == 0 {
                    knot.radius.min(knots[other].radius * 1.60)
                } else {
                    knot.radius
                };
                let direction = directions[slot];
                let cut = cuts[slot];
                // The other openings must rest on the inner side of this
                // ring's plane. Bound its radius by the same test on every
                // neighboring plane before fitting the physical convex hull.
                let cap_clearance = directions
                    .iter()
                    .enumerate()
                    .filter(|&(neighbor, _)| neighbor != slot)
                    .map(|(neighbor, other)| {
                        let cos = direction.dot(*other).clamp(-1.0, 1.0);
                        let sin = (1.0 - cos * cos).sqrt().max(0.005);
                        (cuts[neighbor] - cut * cos) / sin
                    })
                    .fold(f32::INFINITY, f32::min);
                let adjacent_clearance = planes
                    .iter()
                    .map(|&(axis, limit)| {
                        let cos = direction.dot(axis).clamp(-1.0, 1.0);
                        let sin = (1.0 - cos * cos).sqrt().max(0.005);
                        (limit - cut * cos) / sin
                    })
                    .fold(f32::INFINITY, f32::min);
                let tangent_at_cut = direction * if end == 0 { 1.0 } else { -1.0 };
                let ring = skin.ring(Center {
                    point: center.point + direction * cut,
                    tangent: tangent_at_cut,
                    side: carry_normal(tangent, tangent_at_cut, side),
                    radius: radius.min(0.80 * cap_clearance.min(adjacent_clearance)),
                    station: center.station + if end == 0 { cut } else { -cut },
                    collar: 0.38,
                    wind: center.wind,
                });
                openings.push((ring.first, ring.sides));
                span.rings[end] = Some(ring);
            }
            skin.blend_junction(knot.point, knot.radius, &openings, center.wind)?;
            skin.forks += 1;
        }
        for span in spans {
            let [Some(from), Some(to)] = span.rings else {
                return None;
            };
            skin.wind_ranges[span.to] = [
                ((from.center.station - stations[span.from]) / span.length).clamp(0.0, 0.42),
                ((to.center.station - stations[span.from]) / span.length).clamp(0.58, 1.0),
            ];
            skin.sweep(from, to);
        }
        skin.normals();
        Some(skin)
    }

    pub(super) fn wind_binding(
        &self,
        from: usize,
        to: usize,
        fraction: f32,
    ) -> HornbeamWindBinding {
        let [start, end] = self.wind_ranges[to];
        HornbeamWindBinding::span(from, to, (fraction - start) / (end - start))
    }

    fn ring(&mut self, center: Center) -> Ring {
        let sides = match center.radius {
            r if r >= 0.11 => 14,
            r if r >= 0.025 => 10,
            r if r >= 0.008 => 8,
            r if r >= 0.002 => 6,
            _ => 4,
        };
        let first = self.vertices.len() as u32;
        let across = center.tangent.cross(center.side);
        let phase = center.station * 0.63;
        for i in 0..sides {
            let angle = TAU * i as f32 / sides as f32;
            let (sin, cos) = angle.sin_cos();
            let radial = center.side * cos + across * sin;
            let cross_section = 1.0
                + 0.086 * (2.0 * angle + phase).cos()
                + 0.045 * (3.0 * angle - phase * 0.50).sin();
            let point = center.point + radial * center.radius * cross_section;
            self.vertices.push(WoodVertex {
                point,
                normal: radial,
                grain: center.tangent,
                // A metric lateral projection plus distance from the trunk
                // base gives both incident patches the exact same UV at a joint.
                uv: [point.dot(Vec3::new(0.91, 0.0, 0.4146)), center.station],
                age: ((center.radius / 0.11).sqrt()).clamp(0.0, 1.0),
                collar: center.collar,
                wind: center.wind,
            });
        }
        Ring {
            center,
            first,
            sides,
        }
    }

    fn cap(&mut self, ring: &Ring, tip: bool) {
        for i in 1..ring.sides - 1 {
            let [a, b] = [ring.index(i), ring.index(i + 1)];
            self.indices.extend(if tip {
                [ring.first, a, b]
            } else {
                [ring.first, b, a]
            });
        }
    }

    fn sweep(&mut self, mut from: Ring, to: Ring) {
        let a = from.center;
        let b = to.center;
        let bend = a.tangent.angle_between(b.tangent);
        let length = a.point.distance(b.point);
        let intervals = if length > 0.12 && (bend > 0.24 || a.radius > 0.018) {
            (length / 0.14).ceil().clamp(2.0, 5.0) as u32
        } else {
            1
        };
        for i in 1..intervals {
            let f = i as f32 / intervals as f32;
            let (point, tangent) = wood_span(a.point, b.point, a.tangent, b.tangent, f);
            let from_side = carry_normal(a.tangent, tangent, a.side);
            let to_side = carry_normal(b.tangent, tangent, b.side);
            let ring = self.ring(Center {
                point,
                tangent,
                side: from_side.lerp(to_side, f).normalize_or(from_side),
                radius: a.radius + (b.radius - a.radius) * f,
                station: a.station + (b.station - a.station) * f,
                collar: a.collar * (1.0 - f).powi(4) + b.collar * f.powi(4),
                wind: HornbeamWindBinding::span(
                    a.wind.joints[0] as usize,
                    b.wind.joints[0] as usize,
                    f,
                ),
            });
            self.stitch(&from, &ring);
            from = ring;
        }
        self.stitch(&from, &to);
    }

    fn stitch(&mut self, from: &Ring, to: &Ring) {
        let (mut i, mut j) = (0, 0);
        while i < from.sides || j < to.sides {
            let a = from.index(i);
            let b = to.index(j);
            if (i + 1) * to.sides <= (j + 1) * from.sides {
                i += 1;
                self.indices.extend([a, from.index(i), b]);
            } else {
                j += 1;
                self.indices.extend([a, to.index(j), b]);
            }
        }
    }

    fn blend_junction(
        &mut self,
        center: Vec3,
        radius: f32,
        rings: &[(u32, u32)],
        wind: HornbeamWindBinding,
    ) -> Option<()> {
        let faces = junction(center, rings, &self.vertices)?;
        if radius < 0.011 {
            self.indices.extend(faces);
            return Some(());
        }
        let interior = rings
            .iter()
            .flat_map(|&(first, n)| first..first + n)
            .map(|i| self.vertices[i as usize].point)
            .sum::<Vec3>()
            / rings.iter().map(|&(_, n)| n).sum::<u32>() as f32;
        let mut splits = std::collections::BTreeMap::new();
        for tri in faces.chunks_exact(3) {
            let mut perimeter = Vec::with_capacity(6);
            for edge in 0..3 {
                let a = tri[edge];
                let b = tri[(edge + 1) % 3];
                perimeter.push(a);
                if rings.iter().any(|&(first, n)| {
                    (first..first + n).contains(&a) && (first..first + n).contains(&b)
                }) {
                    continue;
                }
                let key = (a.min(b), a.max(b));
                let mid = *splits.entry(key).or_insert_with(|| {
                    let [a, b] = [a, b].map(|i| self.vertices[i as usize]);
                    let id = self.vertices.len() as u32;
                    self.vertices.push(WoodVertex {
                        point: a.point.lerp(b.point, 0.5).lerp(interior, 0.19),
                        normal: (a.normal + b.normal).normalize_or(a.normal),
                        grain: (a.grain + b.grain).normalize_or(a.grain),
                        uv: [(a.uv[0] + b.uv[0]) * 0.5, (a.uv[1] + b.uv[1]) * 0.5],
                        age: (a.age + b.age) * 0.5,
                        collar: 0.82,
                        wind,
                    });
                    id
                });
                perimeter.push(mid);
            }
            // Fan about the original face centroid on the same inward ray,
            // preserving shared edges and the local saddle at the branch base.
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| self.vertices[i as usize]);
            let index = self.vertices.len() as u32;
            self.vertices.push(WoodVertex {
                point: ((a.point + b.point + c.point) / 3.0).lerp(interior, 0.13),
                normal: (a.normal + b.normal + c.normal).normalize_or(a.normal),
                grain: (a.grain + b.grain + c.grain).normalize_or(a.grain),
                uv: [
                    (a.uv[0] + b.uv[0] + c.uv[0]) / 3.0,
                    (a.uv[1] + b.uv[1] + c.uv[1]) / 3.0,
                ],
                age: (a.age + b.age + c.age) / 3.0,
                collar: 1.0,
                wind,
            });
            for i in 0..perimeter.len() {
                self.indices
                    .extend([perimeter[i], perimeter[(i + 1) % perimeter.len()], index]);
            }
        }
        Some(())
    }

    pub(crate) fn normals(&mut self) {
        let mut normals = vec![Vec3::ZERO; self.vertices.len()];
        for tri in self.indices.chunks_exact(3) {
            let a = self.vertices[tri[0] as usize].point;
            let b = self.vertices[tri[1] as usize].point;
            let c = self.vertices[tri[2] as usize].point;
            let face = (b - a).cross(c - a);
            for &i in tri {
                normals[i as usize] += face;
            }
        }
        for (v, normal) in self.vertices.iter_mut().zip(normals) {
            v.normal = normal.normalize_or(v.normal);
        }
    }
}

fn separate_openings(directions: &mut [Vec3]) {
    for _ in 0..12 {
        for i in 0..directions.len() {
            for j in i + 1..directions.len() {
                if directions[i].dot(directions[j]) > 0.946 {
                    let push = (directions[i] - directions[j])
                        .normalize_or(directions[i].any_orthonormal_vector())
                        * 0.047;
                    directions[i] = (directions[i] + push).normalize();
                    directions[j] = (directions[j] - push).normalize();
                }
            }
        }
    }
}

/// Remove the supporting caps of a hull built directly on the wooden sleeves.
/// The remaining faces connect the exact ring indices and positions.
fn junction(center: Vec3, rings: &[(u32, u32)], wood: &[WoodVertex]) -> Option<Vec<u32>> {
    let scale = rings
        .iter()
        .flat_map(|&(first, n)| first..first + n)
        .map(|i| wood[i as usize].point.distance(center))
        .fold(0.0_f32, f32::max);
    let mut points = Vec::new();
    let mut ids = Vec::new();
    for (i, &(first, count)) in rings.iter().enumerate() {
        for index in first..first + count {
            let p = (wood[index as usize].point - center) / scale;
            points.push(Vector::new(p.x, p.y, p.z));
            ids.push((i, index));
        }
    }
    let (vertices, faces) = try_convex_hull(&points).ok()?;
    if vertices.len() != points.len() {
        return None;
    }
    let mapped: Vec<_> = vertices
        .iter()
        .map(|v| {
            points
                .iter()
                .position(|p| p.distance_squared(*v) < 1.0e-10)
                .map(|i| ids[i])
        })
        .collect::<Option<_>>()?;
    let mut mesh = Vec::new();
    for [a, b, c] in faces {
        let [(ra, ia), (rb, ib), (rc, ic)] = [a, b, c].map(|i| mapped[i as usize]);
        if ra != rb || rb != rc {
            mesh.extend([ia, ib, ic]);
        }
    }
    Some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grow::reserve_fork_growth;

    fn segment_crosses_face(a: Vec3, b: Vec3, [p, q, r]: [Vec3; 3]) -> bool {
        let d = b - a;
        let left = q - p;
        let right = r - p;
        let cross = d.cross(right);
        let determinant = left.dot(cross);
        if determinant.abs() < 1.0e-9 {
            return false;
        }
        let offset = a - p;
        let u = offset.dot(cross) / determinant;
        let offset_cross = offset.cross(left);
        let v = d.dot(offset_cross) / determinant;
        let t = right.dot(offset_cross) / determinant;
        u > 0.0001 && v > 0.0001 && u + v < 0.9999 && (0.0001..0.9999).contains(&t)
    }

    fn crossings(skin: &WoodSkin) -> usize {
        let triangles: Vec<_> = skin.indices.chunks_exact(3).collect();
        let points = |ids: &[u32]| std::array::from_fn(|i| skin.vertices[ids[i] as usize].point);
        let mut hits = 0;
        for (i, &a) in triangles.iter().enumerate() {
            let p = points(a);
            for &b in &triangles[i + 1..] {
                if a.iter().any(|v| b.contains(v)) {
                    continue;
                }
                let q = points(b);
                hits += usize::from((0..3).any(|j| {
                    segment_crosses_face(p[j], p[(j + 1) % 3], q)
                        || segment_crosses_face(q[j], q[(j + 1) % 3], p)
                }));
            }
        }
        hits
    }

    #[test]
    fn hornbeam_growth_reserves_clearance_for_narrow_and_adjacent_forks() {
        let knot = |point, radius, parent| WoodKnot {
            point,
            radius,
            parent,
        };
        let root = knot(Vec3::ZERO, 0.11, None);
        let joint = knot(Vec3::Y, 0.10, Some(0));
        let leader = knot(Vec3::Y * 2.0, 0.075, Some(1));
        let lateral = knot(Vec3::new(0.7, 1.45, 0.02), 0.05, Some(1));
        let close = knot(Vec3::new(0.045, 1.8, 0.01), 0.045, Some(1));
        let short_leader = knot(Vec3::new(0.005, 1.025, 0.0), 0.073, Some(1));
        let continuation = knot(Vec3::new(0.04, 1.8, 0.02), 0.066, Some(2));
        let next_lateral = knot(Vec3::new(-0.3, 1.385, 0.05), 0.044, Some(2));
        for (name, mut fixture) in [
            ("open fork", vec![root, joint, leader, lateral]),
            ("narrow fork", vec![root, joint, leader, close]),
            (
                "adjacent forks",
                vec![
                    root,
                    joint,
                    short_leader,
                    lateral,
                    continuation,
                    next_lateral,
                ],
            ),
        ] {
            reserve_fork_growth(&mut fixture);
            let skin = WoodSkin::build(&fixture).unwrap();
            let hits = crossings(&skin);
            println!("{name}: {hits} strict crossings");
            assert_eq!(hits, 0, "{name}");
        }
    }
}
