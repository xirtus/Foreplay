// SPDX-License-Identifier: MPL-2.0
//! Thin, welded snow volumes deposited on the existing rock and bark surfaces.

use crate::rainline::{Mesh, Vertex, snow_impact};
use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_flora::hornbeam::HornbeamWindPose;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Stable snow source with a rest-space anchor and the host's wind binding.
#[derive(Clone, Copy, Debug)]
pub(super) struct CapAnchor {
    pub id: u32,
    pub center: Vec3,
    pub mass_kg: f64,
    pub branch: bool,
    pub skin: [u32; 2],
    pub triangle_count: usize,
}

impl CapAnchor {
    pub(super) fn posed(self, poses: &[HornbeamWindPose]) -> Vec3 {
        let [indices, weight] = self.skin;
        if indices == 0 {
            return self.center;
        }
        let sample = |index| {
            let pose = poses.get(index as usize)?;
            Some(
                Quat::from_array(pose.rotation) * self.center
                    + Vec3::new(
                        pose.translation[0],
                        pose.translation[1],
                        pose.translation[2],
                    ),
            )
        };
        let Some(first) = sample(indices & 0xffff) else {
            return self.center;
        };
        let second = sample(indices >> 16).unwrap_or(first);
        first.lerp(second, f32::from_bits(weight))
    }
}

#[derive(Debug, Default)]
pub(super) struct Caps {
    pub patches: Vec<CapAnchor>,
    meshes: Vec<Mesh>,
}

type Grid = [i32; 2];
type Face = [Grid; 3];

#[derive(Clone, Copy)]
struct Site {
    center: Vec2,
    half: Vec2,
    min_y: f32,
    pitch: f32,
    branch: bool,
}

#[derive(Clone, Copy)]
struct Sample {
    y: f32,
    normal: Vec3,
    skin: [u32; 2],
}

impl Caps {
    pub(super) fn cook(solid: &Mesh, hero: &Mesh, root: Vec3) -> Self {
        let mut caps = Self::default();
        for site in [
            Site {
                center: Vec2::new(29.0, 33.0),
                half: Vec2::new(6.85, 7.0),
                min_y: f32::NEG_INFINITY,
                pitch: 0.090,
                branch: false,
            },
            Site {
                center: root.xz(),
                half: Vec2::new(11.0, 9.0),
                min_y: f32::NEG_INFINITY,
                pitch: 0.109,
                branch: false,
            },
            Site {
                center: root.xz(),
                half: Vec2::splat(7.0),
                min_y: root.y + 1.2,
                pitch: 0.049,
                branch: true,
            },
        ] {
            caps.deposit(if site.branch { hero } else { solid }, site);
        }
        caps
    }

    pub(super) fn mesh(&self, omitted: &[u32]) -> Mesh {
        let mut result = Mesh::default();
        for (anchor, mesh) in self.patches.iter().zip(&self.meshes) {
            if omitted.contains(&anchor.id) {
                continue;
            }
            let offset = result.vertices.len() as u32;
            result.vertices.extend_from_slice(&mesh.vertices);
            result
                .indices
                .extend(mesh.indices.iter().map(|i| i + offset));
        }
        result
    }

    fn deposit(&mut self, source: &Mesh, site: Site) {
        let height = sample_roofs(source, site);
        let deposit = height
            .iter()
            .filter_map(|(&key, &sample)| {
                let amount = thickness(&height, key, sample, site);
                (amount >= 0.004).then_some((key, amount))
            })
            .collect::<BTreeMap<_, _>>();
        let mut faces = Vec::new();
        let mut incident: BTreeMap<Grid, Vec<usize>> = BTreeMap::new();
        for &a in height.keys() {
            let [x, z] = a;
            let [b, c, d] = [[x, z + 1], [x + 1, z], [x + 1, z + 1]];
            for face in [[a, b, c], [c, b, d]] {
                if !face.iter().all(|k| deposit.contains_key(k)) {
                    continue;
                }
                let ys = face.map(|k| height[&k].y);
                let span = ys.into_iter().fold(f32::NEG_INFINITY, f32::max)
                    - ys.into_iter().fold(f32::INFINITY, f32::min);
                if span > site.pitch * 1.8 {
                    continue; // do not bridge detached branches or separate rock tiers
                }
                for key in face {
                    incident.entry(key).or_default().push(faces.len());
                }
                faces.push(face);
            }
        }
        let mut marked = vec![false; faces.len()];
        let mut queue = VecDeque::new();
        let mut connected = Vec::new();
        for first in 0..faces.len() {
            if marked[first] {
                continue;
            }
            marked[first] = true;
            queue.push_back(first);
            let mut ids = Vec::new();
            while let Some(index) = queue.pop_front() {
                ids.push(index);
                for key in faces[index] {
                    for &next in &incident[&key] {
                        if !marked[next] {
                            marked[next] = true;
                            queue.push_back(next);
                        }
                    }
                }
            }
            if ids.len() >= if site.branch { 6 } else { 14 } {
                connected.push(ids);
            }
        }
        // This viewport tier budgets connected deposits, keeping the broad exposed
        // shelves and crown load before the smallest isolated patches.
        connected.sort_by_key(|part| (std::cmp::Reverse(part.len()), part[0]));
        connected.truncate(if site.branch { 72 } else { 45 });
        for part in connected {
            let (mesh, anchor) = build_patch(
                &part.iter().map(|&index| faces[index]).collect::<Vec<_>>(),
                &height,
                &deposit,
                site,
                (self.patches.len() + 1) as u32,
            );
            self.patches.push(anchor);
            self.meshes.push(mesh);
        }
    }
}

fn sample_roofs(source: &Mesh, site: Site) -> BTreeMap<Grid, Sample> {
    let mut field = BTreeMap::<Grid, Sample>::new();
    let min = site.center - site.half;
    let max = site.center + site.half;
    for tri in source.indices.chunks_exact(3) {
        let surface = source.vertices[tri[0] as usize].surface;
        if if site.branch {
            surface != 28
        } else {
            !matches!(surface, 1 | 19 | 27 | 63)
        } {
            continue;
        }
        let verts = [tri[0], tri[1], tri[2]].map(|index| source.vertices[index as usize]);
        let p = verts.map(|v| Vec3::from_array(v.position));
        let xy = p.map(|v| v.xz());
        let low = xy[0].min(xy[1]).min(xy[2]);
        let high = xy[0].max(xy[1]).max(xy[2]);
        if low.x > max.x || low.y > max.y || high.x < min.x || high.y < min.y {
            continue;
        }
        let a = xy[1] - xy[0];
        let b = xy[2] - xy[0];
        let det = a.perp_dot(b);
        if det.abs() < 1e-9 {
            continue;
        }
        let lo = (low.max(min) / site.pitch).ceil().as_ivec2();
        let hi = (high.min(max) / site.pitch).floor().as_ivec2();
        for z in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let at = Vec2::new(x as f32, z as f32) * site.pitch;
                let d = at - xy[0];
                let u = d.perp_dot(b) / det;
                let v = a.perp_dot(d) / det;
                let w = [1.0 - u - v, u, v];
                if w.into_iter().any(|f| f < -0.0001) {
                    continue;
                }
                let y = (0..3).map(|i| w[i] * p[i].y).sum::<f32>();
                if y < site.min_y || field.get(&[x, z]).is_some_and(|s| y <= s.y) {
                    continue;
                }
                let normal = (0..3)
                    .map(|i| w[i] * Vec3::from_array(verts[i].normal))
                    .sum::<Vec3>()
                    .normalize_or(Vec3::Y);
                let nearest = (0..3).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap();
                field.insert(
                    [x, z],
                    Sample {
                        y,
                        normal,
                        skin: verts[nearest].skin,
                    },
                );
            }
        }
    }
    field
}

fn smooth(min: f32, max: f32, value: f32) -> f32 {
    let t = ((value - min) / (max - min)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn thickness(field: &BTreeMap<Grid, Sample>, [x, z]: Grid, sample: Sample, site: Site) -> f32 {
    let slope = smooth(if site.branch { 0.50 } else { 0.48 }, 0.93, sample.normal.y);
    if slope <= 0.0 {
        return 0.0;
    }
    // A short upwind scan approximates oblique snowfall visibility. Upstream
    // crests shelter the immediate lee without erasing snow already deposited.
    let shelter = [(1, -1), (2, -1), (3, -2), (4, -2)]
        .iter()
        .filter_map(|(dx, dz)| {
            field.get(&[x - dx, z - dz]).map(|roof| {
                roof.y - sample.y - Vec2::new(*dx as f32, *dz as f32).length() * site.pitch * 0.75
            })
        })
        .fold(0.0f32, f32::max);
    let drift = 0.84
        + 0.20 * (x as f32 * site.pitch * 2.1 + z as f32 * site.pitch * 1.3).sin()
        + 0.09 * (x as f32 * 0.13 - z as f32 * 0.18).sin()
        + 0.11 * sample.normal.x;
    let scale = if site.branch { 0.105 } else { 0.187 };
    scale * slope * drift * (1.0 - 0.74 * smooth(0.012, 0.21, shelter))
}

fn build_patch(
    faces: &[Face],
    field: &BTreeMap<Grid, Sample>,
    deposit: &BTreeMap<Grid, f32>,
    site: Site,
    id: u32,
) -> (Mesh, CapAnchor) {
    let mut boundary = BTreeSet::new();
    for face in faces {
        for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            if !boundary.remove(&(b, a)) {
                boundary.insert((a, b));
            }
        }
    }
    let rim = boundary
        .iter()
        .flat_map(|&(a, b)| [a, b])
        .collect::<BTreeSet<_>>();
    let keys = faces.iter().flatten().copied().collect::<BTreeSet<_>>();
    let mut mesh = Mesh::default();
    let mut nodes = BTreeMap::new();
    let mut center = Vec3::ZERO;
    let mut weighted_skin = [0; 2];
    let mut thickest = 0.0;
    let mut volume = 0.0;
    for &key in &keys {
        let sample = field[&key];
        let body = Vec3::new(
            key[0] as f32 * site.pitch,
            sample.y,
            key[1] as f32 * site.pitch,
        );
        let inward = if site.branch { 0.0035 } else { 0.016 };
        let taper = if rim.contains(&key) { 0.31 } else { 1.0 };
        let thickness = (deposit[&key] * taper).max(if site.branch { 0.006 } else { 0.023 });
        let outer = body + Vec3::Y * thickness;
        let top = mesh.vertices.len() as u32;
        for (p, n) in [
            (outer, sample.normal),
            (body - Vec3::Y * inward, -sample.normal),
        ] {
            let mut v = Vertex::new(p, n, [0.22, 0.025, 0.035], snow_impact::SURFACE)
                .with_uv(p.x * 2.1, p.z * 2.1);
            v.skin = sample.skin;
            mesh.vertices.push(v);
        }
        nodes.insert(key, (top, thickness));
        center += outer;
        if thickness > thickest {
            weighted_skin = sample.skin;
            thickest = thickness;
        }
    }
    for f in faces {
        let [a, b, c] = f.map(|key| nodes[&key].0);
        mesh.indices
            .extend_from_slice(&[a, b, c, c + 1, b + 1, a + 1]);
        volume += (f.into_iter().map(|k| nodes[k].1).sum::<f32>() / 6.0) * site.pitch.powi(2);
    }
    for (a, b) in boundary {
        let a = nodes[&a].0;
        let b = nodes[&b].0;
        mesh.indices
            .extend_from_slice(&[b, a, a + 1, b, a + 1, b + 1]);
    }
    round_over(&mut mesh);
    let mut normals = vec![Vec3::ZERO; mesh.vertices.len()];
    for face in mesh.indices.chunks_exact(3) {
        let a = Vec3::from_array(mesh.vertices[face[0] as usize].position);
        let b = Vec3::from_array(mesh.vertices[face[1] as usize].position);
        let c = Vec3::from_array(mesh.vertices[face[2] as usize].position);
        let n = (b - a).cross(c - a);
        for i in face {
            normals[*i as usize] += n;
        }
    }
    for (v, n) in mesh.vertices.iter_mut().zip(normals) {
        v.normal = n.normalize_or(Vec3::from_array(v.normal)).to_array();
    }
    let anchor = CapAnchor {
        id,
        center: center / keys.len() as f32,
        mass_kg: f64::from(volume) * 310.0,
        branch: site.branch,
        skin: weighted_skin,
        triangle_count: mesh.indices.len() / 3,
    };
    (mesh, anchor)
}

/// Round the exposed corners of the projected lattice with one welded Loop pass.
/// Partial smoothing retains the bark/rock seat under the deposit.
fn round_over(mesh: &mut Mesh) {
    let edge = |a: u32, b: u32| (a.min(b), a.max(b));
    let mut edges = BTreeMap::<(u32, u32), Vec<u32>>::new();
    for f in mesh.indices.chunks_exact(3) {
        for (a, b, c) in [(f[0], f[1], f[2]), (f[1], f[2], f[0]), (f[2], f[0], f[1])] {
            edges.entry(edge(a, b)).or_default().push(c);
        }
    }
    let source = mesh.vertices.clone();
    let p = |i: u32| Vec3::from_array(source[i as usize].position);
    let mut neighbors = vec![(Vec3::ZERO, 0u32); source.len()];
    let mut midpoint = BTreeMap::new();
    let set_position = |v: &mut Vertex, at: Vec3| {
        v.position = at.to_array();
        v.uv = [at.x * 2.1, at.z * 2.1];
    };
    for ((a, b), opposite) in edges {
        neighbors[a as usize].0 += p(b);
        neighbors[a as usize].1 += 1;
        neighbors[b as usize].0 += p(a);
        neighbors[b as usize].1 += 1;
        let center = (p(a) + p(b)) * 0.5;
        let at = match opposite.as_slice() {
            &[c, d] => center.lerp((p(c) + p(d)) * 0.5, 0.21),
            _ => center,
        };
        let (mut v, other) = (source[a as usize], source[b as usize]);
        if v.skin[0] == other.skin[0] {
            v.skin[1] =
                ((f32::from_bits(v.skin[1]) + f32::from_bits(other.skin[1])) * 0.5).to_bits();
        }
        set_position(&mut v, at);
        midpoint.insert((a, b), mesh.vertices.len() as u32);
        mesh.vertices.push(v);
    }
    for (i, (sum, count)) in neighbors.into_iter().enumerate() {
        let at = p(i as u32).lerp(sum / count as f32, 0.30);
        set_position(&mut mesh.vertices[i], at);
    }
    let coarse = std::mem::take(&mut mesh.indices);
    mesh.indices.reserve(coarse.len() * 4);
    for f in coarse.chunks_exact(3) {
        let (a, b, c) = (f[0], f[1], f[2]);
        let (ab, bc, ca) = (
            midpoint[&edge(a, b)],
            midpoint[&edge(b, c)],
            midpoint[&edge(c, a)],
        );
        mesh.indices
            .extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_deposit_over_actual_rock_and_skinned_branches_and_can_shed() {
        fn plane(mesh: &mut Mesh, surface: u32, skin: [u32; 2]) {
            mesh.vertices = [
                [-0.35, 0.0, -0.32],
                [-0.35, 0.0, 0.32],
                [0.35, 0.0, -0.32],
                [0.35, 0.0, 0.32],
            ]
            .map(|p| {
                let mut v = Vertex::new(Vec3::from_array(p), Vec3::Y, [1.0; 3], surface);
                v.skin = skin;
                v
            })
            .to_vec();
            mesh.indices = vec![0, 1, 2, 2, 1, 3];
        }
        let mut input = Mesh::default();
        let mut caps = Caps::default();
        let site = Site {
            center: Vec2::ZERO,
            half: Vec2::splat(1.0),
            min_y: -1.0,
            pitch: 0.051,
            branch: false,
        };
        plane(&mut input, 1, [0, 0]);
        caps.deposit(&input, site);
        plane(&mut input, 28, [0x0001_0001, 0]);
        caps.deposit(
            &input,
            Site {
                branch: true,
                ..site
            },
        );
        assert_eq!(caps.patches.len(), 2);
        let anchor = caps.patches[1];
        assert!(anchor.branch && anchor.mass_kg > 0.0);
        assert_eq!(anchor.skin, [0x0001_0001, 0]);
        let all = caps.mesh(&[]);
        all.validate().unwrap();
        let remaining = caps.mesh(&[anchor.id]);
        remaining.validate().unwrap();
        assert_eq!(
            all.indices.len() - remaining.indices.len(),
            3 * anchor.triangle_count
        );
        for mesh in &caps.meshes {
            let mut incidence = BTreeMap::new();
            for f in mesh.indices.chunks_exact(3) {
                for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                    *incidence.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
            assert!(incidence.values().all(|&n| n == 2));
        }
    }
}
