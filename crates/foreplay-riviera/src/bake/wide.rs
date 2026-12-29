// SPDX-License-Identifier: MPL-2.0
//! Four sibling boxes or four triangles per SIMD operation. Only the
//! nearest distance matters to the bake. Directions, distances, normal
//! smoothing, and accumulation order stay identical to the scalar path.
//! Keep the old tree for parallel-to-slab rays and small inputs.

use super::Tree;
use bevy_math::{Vec3, Vec4};

type Wide = [Vec4; 3];

fn lanes(v: [Vec3; 4]) -> Wide {
    [0, 1, 2].map(|k| Vec4::from_array(v.map(|p| p[k])))
}

fn splat(v: Vec3) -> Wide {
    [Vec4::splat(v.x), Vec4::splat(v.y), Vec4::splat(v.z)]
}

fn cross(a: Wide, b: Wide) -> Wide {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: Wide, b: Wide) -> Vec4 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The same triangles in terms of the first point and both edges, as in
/// [`Tree::hit`]. Transpose once per bake and reuse across all probes.
struct Packet {
    p: Wide,
    e: Wide,
    f: Wide,
}
impl Packet {
    fn new(t: &[[Vec3; 3]]) -> Self {
        // Repeated triangles in an incomplete packet cannot change the minimum.
        let [p, q, r] = [0, 1, 2].map(|k| lanes([0, 1, 2, 3].map(|i| t[i.min(t.len() - 1)][k])));
        Self {
            p,
            e: [0, 1, 2].map(|k| q[k] - p[k]),
            f: [0, 1, 2].map(|k| r[k] - p[k]),
        }
    }

    fn nearest(&self, from: &Wide, dir: &Wide, far: Vec4) -> Vec4 {
        let h = cross(*dir, self.f);
        let det = dot(self.e, h);
        let lit = det.abs().cmpge(Vec4::splat(1e-12));
        let divisor = Vec4::select(lit, det, Vec4::ONE);
        // Keep the three divisions explicit. Array maps in the ray loop
        // otherwise compile to out-of-line try_map calls on Apple silicon.
        let s = [
            (from[0] - self.p[0]) / divisor,
            (from[1] - self.p[1]) / divisor,
            (from[2] - self.p[2]) / divisor,
        ];
        let u = dot(s, h);
        let c = cross(s, self.e);
        let v = dot(*dir, c);
        let t = dot(self.f, c);
        let good = lit
            & u.cmpge(Vec4::ZERO)
            & v.cmpge(Vec4::ZERO)
            & (u + v).cmple(Vec4::ONE)
            & t.cmpgt(Vec4::ZERO);
        Vec4::select(good & t.cmplt(far), t, far)
    }
}

#[derive(Clone, Copy, Default)]
struct Link {
    // Zero packets means the link points to a child block. Leaves have
    // at most six triangles, i.e. either one or two packets.
    first: u32,
    packets: u32,
}

#[derive(Default)]
struct Block {
    // Low and high planes for each axis across the four siblings.
    bounds: [[Vec4; 2]; 3],
    links: [Link; 4],
    active: u32,
}

impl Block {
    #[inline(always)]
    fn intersect(&self, from: Wide, inv: Wide, flip: [bool; 3], far: f32) -> (u32, [f32; 4]) {
        // The sign of the reciprocal orders both planes for every box on
        // this ray. Subtract then multiply as in the scalar slab test.
        let slab = |k: usize| {
            let first = usize::from(flip[k]);
            let enter = (self.bounds[k][first] - from[k]) * inv[k];
            let exit = (self.bounds[k][1 - first] - from[k]) * inv[k];
            (enter, exit)
        };
        let (u, x) = slab(0);
        let (v, y) = slab(1);
        let (w, z) = slab(2);
        let a = u.max(v).max(w).max(Vec4::ZERO);
        let b = x.min(y).min(z).min(Vec4::splat(far));
        (a.cmple(b).bitmask() & self.active, a.to_array())
    }
}

pub(super) struct Sky<'a> {
    tree: &'a Tree,
    root: Link,
    blocks: Vec<Block>,
    packets: Vec<Packet>,
}

impl<'a> Sky<'a> {
    pub(super) fn new(tree: &'a Tree) -> Self {
        let mut out = Self {
            tree,
            root: Link::default(),
            blocks: Vec::with_capacity(tree.nodes.len().div_ceil(3)),
            packets: Vec::with_capacity(tree.tris.len().div_ceil(3)),
        };
        if tree.tris.len() > 6 {
            out.root = out.collect(0);
        }
        out
    }
    // Fold two levels at a time, keeping the original child order.
    fn collect(&mut self, idx: usize) -> Link {
        let (_, _, first, count) = self.tree.nodes[idx];
        if count != 0 {
            let begin = self.packets.len();
            self.packets.extend(
                self.tree.tris[first as usize..(first + count) as usize]
                    .chunks(4)
                    .map(Packet::new),
            );
            return Link {
                first: begin as u32,
                packets: (self.packets.len() - begin) as u32,
            };
        }
        let id = self.blocks.len();
        self.blocks.push(Block::default());
        let mut block = Block::default();
        let mut lane = 0;
        for child in [first, first + 1] {
            let (_, _, sub, n) = self.tree.nodes[child as usize];
            let (start, end) = if n == 0 {
                (sub, sub + 1)
            } else {
                (child, child)
            };
            for k in start..=end {
                let (lo, hi, _, _) = self.tree.nodes[k as usize];
                for axis in 0..3 {
                    block.bounds[axis][0][lane] = lo[axis];
                    block.bounds[axis][1][lane] = hi[axis];
                }
                block.links[lane] = self.collect(k as usize);
                block.active |= 1 << lane;
                lane += 1;
            }
        }
        self.blocks[id] = block;
        Link {
            first: id as u32,
            packets: 0,
        }
    }

    pub(super) fn nearest(&self, origin: Vec3, direction: Vec3, limit: f32) -> Option<f32> {
        let reciprocal = direction.recip();
        // The scalar slab test defines the 0 * infinity boundary case.
        if !reciprocal.is_finite() || self.tree.tris.len() <= 6 {
            return self.tree.hit(origin, direction, limit, false).map(|r| r.0);
        }
        let (from, dir, inv) = (splat(origin), splat(direction), splat(reciprocal));
        let flip = [reciprocal.x < 0.0, reciprocal.y < 0.0, reciprocal.z < 0.0];
        let mut far = limit;
        // Median splits down to <= 6 of at most u32::MAX triangles give
        // <= 15 four-way splits. Each leaves up to 3 links on the stack.
        let mut stack = [Link::default(); 48];
        let mut near = [0.; 48];
        stack[0] = self.root;
        let mut top = 1;
        while top > 0 {
            top -= 1;
            // Siblings nearer to the ray may have shortened the search.
            if near[top] > far {
                continue;
            }
            let Link { first, packets } = stack[top];
            if packets > 0 {
                // Only the minimum distance leaves this leaf. Keep a minimum
                // per lane and reduce once, even for two-packet leaves.
                let leaf = &self.packets[first as usize..(first + packets) as usize];
                far = leaf
                    .iter()
                    .fold(Vec4::splat(far), |best, p| p.nearest(&from, &dir, best))
                    .min_element();
            } else {
                let b = &self.blocks[first as usize];
                let (mut active, entry) = b.intersect(from, inv, flip, far);
                while active != 0 {
                    let lane = active.trailing_zeros();
                    near[top] = entry[lane as usize];
                    stack[top] = b.links[lane as usize];
                    top += 1;
                    active &= active - 1;
                }
            }
        }
        (far < limit).then_some(far)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_panels_keep_distance_limits_in_all_octants() {
        // 160 triangles give five per leaf, so the closest hit may belong
        // to either packet. The panels share edges and have zero thickness.
        let mut triangles = Vec::new();
        for i in 0..40 {
            for side in [-1.0, 1.0] {
                let z = side * (1.0 + i as f32 * 0.25);
                let a = Vec3::new(-2.0, -2.0, z);
                let b = Vec3::new(2.0, 2.0, z);
                triangles.push([a, Vec3::new(2.0, -2.0, z), b]);
                triangles.push([a, b, Vec3::new(-2.0, 2.0, z)]);
            }
        }
        let tree = Tree::new(triangles);
        let sky = Sky::new(&tree);
        for x in [-0.5, 0.5] {
            for y in [-0.5, 0.5] {
                for z in [-1.0, 1.0] {
                    let d = Vec3::new(x, y, z);
                    // Through the centre seam, across the panel, and at a corner.
                    let offset = Vec3::new(x, y, 0.0);
                    for p in [-offset, Vec3::ZERO, offset * 3.0] {
                        for limit in [1.0, 1.0 + f32::EPSILON, 20.0] {
                            let hit = sky.nearest(p, d, limit).map(f32::to_bits);
                            assert_eq!(hit, (limit > 1.0).then_some(1.0f32.to_bits()));
                        }
                    }
                }
            }
        }
    }

    /// Compare full precision including hits at shared edges, tangents,
    /// degenerate faces, axis-parallel rays and partially filled packets.
    #[test]
    fn sky_matches_scalar_nearest_hits_bit_for_bit() {
        let mut seed = 3u64;
        let mut coord = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 40) as f32) / (1 << 23) as f32 - 1.0
        };
        let mut point = || Vec3::new(coord(), coord(), coord());
        let mut triangles = vec![[Vec3::ZERO; 3], [Vec3::ZERO, Vec3::X, Vec3::Y]];
        triangles.extend((0..503).map(|_| [point(), point(), point()]));
        let mut probes = super::super::rays(80);
        probes.extend([
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::ZERO,
            Vec3::ONE.normalize(),
        ]);
        for n in [0, 1, 2, 6, 7, 9, 13, 23, 39, 75, triangles.len()] {
            let tree = Tree::new(triangles[..n].to_vec());
            let sky = Sky::new(&tree);
            for p in [
                Vec3::ZERO,
                Vec3::X,
                Vec3::Y,
                Vec3::Z,
                point(),
                point(),
                point(),
            ] {
                for &d in &probes {
                    for reach in [0.004, 0.5, 1.1, 80.0] {
                        let got = sky.nearest(p, d, reach).map(f32::to_bits);
                        let expected = tree.hit(p, d, reach, false).map(|h| h.0.to_bits());
                        assert_eq!(
                            got, expected,
                            "{n} triangles, {p:?} along {d:?} for {reach}"
                        );
                    }
                }
            }
        }
    }
}
