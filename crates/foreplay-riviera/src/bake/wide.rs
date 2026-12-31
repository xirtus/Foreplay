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
        // Division-free Möller–Trumbore fast-reject: skips all 3 vector divisions on misses
        // while falling through to the exact division path whenever any lane may hit.
        let s_raw = [
            from[0] - self.p[0],
            from[1] - self.p[1],
            from[2] - self.p[2],
        ];
        let sgn = Vec4::select(det.cmpge(Vec4::ZERO), Vec4::ONE, Vec4::splat(-1.0));
        let det_s = det * sgn;
        let slack = det_s * Vec4::splat(1e-5);
        let u_s = dot(s_raw, h) * sgn;
        let pass_u = lit & u_s.cmpge(-slack) & u_s.cmple(det_s + slack);
        if pass_u.bitmask() == 0 {
            return far;
        }
        let c_raw = cross(s_raw, self.e);
        let v_s = dot(*dir, c_raw) * sgn;
        let t_s = dot(self.f, c_raw) * sgn;
        let pass_all = pass_u
            & v_s.cmpge(-slack)
            & (u_s + v_s).cmple(det_s + slack)
            & t_s.cmpgt(-slack)
            & t_s.cmplt(far * det_s + slack);
        if pass_all.bitmask() == 0 {
            return far;
        }
        let divisor = Vec4::select(lit, det, Vec4::ONE);
        // Keep the three divisions explicit. Array maps in the ray loop
        // otherwise compile to out-of-line try_map calls on Apple silicon.
        let s = [
            s_raw[0] / divisor,
            s_raw[1] / divisor,
            s_raw[2] / divisor,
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
struct Link(u32);

impl Link {
    // High 2 bits store leaf packet count (0 means internal block; leaves have 1 or 2 packets).
    // Low 30 bits address up to 1,073,741,823 blocks or packets.
    #[inline(always)]
    fn block(index: usize) -> Self {
        assert!(index < (1 << 30), "BVH block index overflow");
        Self(index as u32)
    }

    #[inline(always)]
    fn leaf(first: usize, packets: usize) -> Self {
        assert!(first < (1 << 30), "BVH packet index overflow");
        assert!(packets > 0 && packets <= 3, "BVH leaf packet count out of range");
        Self(((packets as u32) << 30) | first as u32)
    }

    #[inline(always)]
    fn first(self) -> usize {
        (self.0 & ((1 << 30) - 1)) as usize
    }

    #[inline(always)]
    fn packets(self) -> usize {
        (self.0 >> 30) as usize
    }
}

/// Reusable BVH traversal stack hoisted per worker thread across all probe points.
pub(super) struct Scratch {
    stack: [Link; 96],
    near: [f32; 96],
}

impl Scratch {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            stack: [Link::default(); 96],
            near: [0.0; 96],
        }
    }
}

/// Four-wide BVH node sized and aligned to one 128-byte cache line (Apple Silicon / 2× x86 lines).
#[repr(C, align(128))]
#[derive(Default)]
struct Block {
    // Low and high planes for each axis across the four siblings.
    bounds: [[Vec4; 2]; 3],
    links: [Link; 4],
    active: u32,
}

const _: () = assert!(std::mem::size_of::<Block>() == 128);
const _: () = assert!(std::mem::size_of::<Link>() == 4);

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
        if tree.tris.len() > 4 {
            out.root = out.collect(0);
        }
        out
    }
    // Greedily collapse binary nodes into 4-wide blocks by expanding the largest-area
    // internal child, keeping SIMD lanes full and shrinking tree depth.
    fn collect(&mut self, idx: usize) -> Link {
        let (_, _, first, count) = self.tree.nodes[idx];
        if count != 0 {
            let begin = self.packets.len();
            self.packets.extend(
                self.tree.tris[first as usize..(first + count) as usize]
                    .chunks(4)
                    .map(Packet::new),
            );
            return Link::leaf(begin, self.packets.len() - begin);
        }
        let id = self.blocks.len();
        self.blocks.push(Block::default());
        let mut slots = [0u32; 4];
        let mut n_slots = 2usize;
        slots[0] = first;
        slots[1] = first + 1;
        while n_slots < 4 {
            let mut best = None;
            let mut best_area = -1.0f32;
            for (s, &node_idx) in slots[..n_slots].iter().enumerate() {
                let (lo, hi, _, n) = self.tree.nodes[node_idx as usize];
                if n == 0 {
                    let d = hi - lo;
                    let area = d.x * (d.y + d.z) + d.y * d.z;
                    if area > best_area {
                        best_area = area;
                        best = Some(s);
                    }
                }
            }
            let Some(s) = best else { break };
            let (_, _, sub, _) = self.tree.nodes[slots[s] as usize];
            slots[s] = sub;
            slots[n_slots] = sub + 1;
            n_slots += 1;
        }
        let mut block = Block::default();
        for (lane, &k) in slots[..n_slots].iter().enumerate() {
            let (lo, hi, _, _) = self.tree.nodes[k as usize];
            for axis in 0..3 {
                block.bounds[axis][0][lane] = lo[axis];
                block.bounds[axis][1][lane] = hi[axis];
            }
            block.links[lane] = self.collect(k as usize);
            block.active |= 1 << lane;
        }
        self.blocks[id] = block;
        Link::block(id)
    }

    #[cfg(test)]
    pub(super) fn nearest(&self, origin: Vec3, direction: Vec3, limit: f32) -> Option<f32> {
        let reciprocal = direction.recip();
        let flip = [reciprocal.x < 0.0, reciprocal.y < 0.0, reciprocal.z < 0.0];
        let mut scratch = Scratch::new();
        self.nearest_ray(origin, direction, reciprocal, flip, limit, &mut scratch)
    }

    pub(super) fn nearest_ray(
        &self,
        origin: Vec3,
        direction: Vec3,
        reciprocal: Vec3,
        flip: [bool; 3],
        limit: f32,
        scratch: &mut Scratch,
    ) -> Option<f32> {
        if limit <= 0.0 {
            return None;
        }
        // The scalar slab test defines the 0 * infinity boundary case.
        if !reciprocal.is_finite() || self.tree.tris.len() <= 4 {
            return self.tree.hit(origin, direction, limit, false).map(|r| r.0);
        }
        let (from, dir, inv) = (splat(origin), splat(direction), splat(reciprocal));
        let mut far = limit;
        let stack = &mut scratch.stack;
        let near = &mut scratch.near;
        let mut top = 0usize;
        let mut cur = self.root;
        loop {
            let packets = cur.packets();
            let first = cur.first();
            if packets > 0 {
                far = self.packets[first]
                    .nearest(&from, &dir, Vec4::splat(far))
                    .min_element();
                if packets > 1 {
                    for p in &self.packets[first + 1..first + packets] {
                        far = p.nearest(&from, &dir, Vec4::splat(far)).min_element();
                    }
                }
            } else {
                let b = &self.blocks[first];
                let (mut active, entry) = b.intersect(from, inv, flip, far);
                if active != 0 {
                    let l0 = active.trailing_zeros() as usize;
                    active &= active - 1;
                    if active == 0 {
                        // Single hit child: descend directly in registers without touching the stack.
                        cur = b.links[l0];
                        continue;
                    }
                    let l1 = active.trailing_zeros() as usize;
                    active &= active - 1;
                    if active == 0 {
                        // Two hit children: push the farther and descend into the nearer immediately.
                        let (d0, d1) = (entry[l0], entry[l1]);
                        if d0 <= d1 {
                            near[top] = d1;
                            stack[top] = b.links[l1];
                            top += 1;
                            cur = b.links[l0];
                        } else {
                            near[top] = d0;
                            stack[top] = b.links[l0];
                            top += 1;
                            cur = b.links[l1];
                        }
                        continue;
                    }
                    // 3 or 4 hit children: insertion-sort farthest-first, then keep nearest in `cur`.
                    let mut best_link = b.links[l0];
                    let mut best_d = entry[l0];
                    let base = top;
                    let mut push = |d: f32, link: Link, top: &mut usize| {
                        let mut pos = *top;
                        while pos > base && near[pos - 1] < d {
                            near[pos] = near[pos - 1];
                            stack[pos] = stack[pos - 1];
                            pos -= 1;
                        }
                        near[pos] = d;
                        stack[pos] = link;
                        *top += 1;
                    };
                    let d1 = entry[l1];
                    if d1 < best_d {
                        push(best_d, best_link, &mut top);
                        best_d = d1;
                        best_link = b.links[l1];
                    } else {
                        push(d1, b.links[l1], &mut top);
                    }
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let d = entry[lane];
                        if d < best_d {
                            push(best_d, best_link, &mut top);
                            best_d = d;
                            best_link = b.links[lane];
                        } else {
                            push(d, b.links[lane], &mut top);
                        }
                    }
                    cur = best_link;
                    continue;
                }
            }
            loop {
                if top == 0 {
                    return (far < limit).then_some(far);
                }
                top -= 1;
                if near[top] <= far {
                    cur = stack[top];
                    break;
                }
            }
        }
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
