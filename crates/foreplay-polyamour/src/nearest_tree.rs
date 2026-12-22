// SPDX-License-Identifier: MPL-2.0
//! Box tree for closest-item queries, laid out for many queries over many items.
//!
//! A node holds the boxes of up to four children side by side, so one step of a query tests
//! four boxes at once and reads one block of memory. Queries that run in space-filling order
//! ([`along_curve`]) start from the hit of their neighbour, which rules out nearly the whole
//! tree.

use bevy_math::{Vec3, Vec4};
use rayon::prelude::*;

const NONE: u32 = u32::MAX;
/// Subtrees with fewer items are built on one thread.
const SERIAL: usize = 16 * 1024;

type Box3 = (Vec3, Vec3);

#[derive(Clone, Copy, Debug)]
struct Node {
    lo: [Vec4; 3],
    hi: [Vec4; 3],
    /// Node number, or first slot of a leaf, or [`NONE`].
    child: [u32; 4],
    /// Items of a leaf, 0 for a node.
    count: [u32; 4],
}

impl Node {
    const EMPTY: Self = Self {
        lo: [Vec4::INFINITY; 3],
        hi: [Vec4::NEG_INFINITY; 3],
        child: [NONE; 4],
        count: [0; 4],
    };

    fn put(&mut self, k: usize, b: Box3, child: u32, count: u32) {
        for a in 0..3 {
            self.lo[a][k] = b.0[a];
            self.hi[a][k] = b.1[a];
        }
        (self.child[k], self.count[k]) = (child, count);
    }

    fn whole(&self) -> Box3 {
        (
            Vec3::from_array(self.lo.map(Vec4::min_element)),
            Vec3::from_array(self.hi.map(Vec4::max_element)),
        )
    }

    /// Squared distance of `p` to the box of every child.
    #[inline(always)]
    fn distance2(&self, p: &[Vec4; 3]) -> [f32; 4] {
        let side = |a: usize| {
            let d = (self.lo[a] - p[a]).max(p[a] - self.hi[a]).max(Vec4::ZERO);
            d * d
        };
        (side(0) + side(1) + side(2)).to_array()
    }
}

#[derive(Clone, Copy)]
struct Item {
    at: Vec3,
    id: u32,
}

/// Axis to split along, or `None` for a leaf.
fn axis_of(items: &[Item]) -> Option<usize> {
    if items.len() <= 4 {
        return None;
    }
    let grow = |(lo, hi): Box3, i: &Item| (lo.min(i.at), hi.max(i.at));
    let none = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (lo, hi) = if items.len() < 4 * SERIAL {
        items.iter().fold(none, grow)
    } else {
        items
            .par_chunks(SERIAL)
            .map(|c| c.iter().fold(none, grow))
            .reduce(|| none, |a, b| (a.0.min(b.0), a.1.max(b.1)))
    };
    let e = hi - lo;
    let axis = if e.x >= e.y && e.x >= e.z {
        0
    } else if e.y >= e.z {
        1
    } else {
        2
    };
    (e[axis] > 0.0).then_some(axis)
}

fn halve(items: &mut [Item], axis: usize) -> (&mut [Item], &mut [Item]) {
    let half = items.len() / 2;
    items.select_nth_unstable_by(half, |a, b| {
        a.at[axis].total_cmp(&b.at[axis]).then(a.id.cmp(&b.id))
    });
    items.split_at_mut(half)
}

type Part<'a> = (&'a mut [Item], Option<usize>);

/// Lower corner and longest side of the box round `points`; points that are not finite do not
/// count.
fn frame(points: impl Iterator<Item = Vec3>) -> (Vec3, f32) {
    let (lo, hi) = points
        .filter(|p| p.is_finite())
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p), hi.max(p))
        });
    (lo, (hi - lo).max_element())
}

/// Place of `p` on the curve, 21 bits per axis.
fn place(p: Vec3, lo: Vec3, side: f32) -> u64 {
    const TOP: f32 = 2_097_151.0;
    if !(side > 0.0) {
        return 0;
    }
    // `as` maps NaN to 0.
    let c = ((p - lo) / side * TOP)
        .to_array()
        .map(|v| v.min(TOP) as u32);
    spread(c[0]) | spread(c[1]) << 1 | spread(c[2]) << 2
}

/// Where a run of sorted places splits: at the first bit that is not the same in all of them.
/// `None` for a run in one place.
fn cut(keys: &[u64]) -> Option<usize> {
    let (a, b) = (keys.first()?, keys.last()?);
    let differ = a ^ b;
    if differ == 0 {
        return None;
    }
    let top = 63 - differ.leading_zeros();
    Some(keys.partition_point(|k| k >> top & 1 == 0))
}

/// Appends the node over `items`, which are sorted by `keys`, and everything below it.
fn along(
    items: &mut [Item],
    keys: &[u64],
    slot: usize,
    boxes: &[Box3],
    out: &mut Vec<Node>,
) -> Box3 {
    let mid = if items.len() <= 4 { None } else { cut(keys) };
    let Some(mid) = mid else {
        let axis = axis_of(items);
        return build(items, axis, slot, boxes, out);
    };
    let large = items.len() > SERIAL;
    let me = out.len();
    out.push(Node::EMPTY);
    // Runs of up to four children: both halves, halved again where they are not leaves.
    let mut ends = [0; 5];
    let mut parts = 0;
    for (a, b) in [(0, mid), (mid, items.len())] {
        if b - a > 4
            && let Some(m) = cut(&keys[a..b])
        {
            parts += 1;
            ends[parts] = a + m;
        }
        parts += 1;
        ends[parts] = b;
    }
    let mut node = Node::EMPTY;
    let mut below: Vec<(usize, usize, &mut [Item])> = Vec::new();
    let mut rest = items;
    for k in 0..parts {
        let (a, b) = (ends[k], ends[k + 1]);
        let (part, tail) = std::mem::take(&mut rest).split_at_mut(b - a);
        rest = tail;
        if part.len() <= 4 {
            node.put(k, bounds(part, boxes), (slot + a) as u32, (b - a) as u32);
        } else if large {
            below.push((k, a, part));
        } else {
            let child = out.len() as u32;
            let b = along(part, &keys[a..b], slot + a, boxes, out);
            node.put(k, b, child, 0);
        }
    }
    let trees: Vec<(usize, Box3, Vec<Node>)> = below
        .into_par_iter()
        .map(|(k, a, part)| {
            let mut nodes = Vec::with_capacity(part.len() / 2 + 4);
            let keys = &keys[a..a + part.len()];
            let b = along(part, keys, slot + a, boxes, &mut nodes);
            (k, b, nodes)
        })
        .collect();
    append(&mut node, trees, out);
    out[me] = node;
    node.whole()
}

fn bounds(items: &[Item], boxes: &[Box3]) -> Box3 {
    items
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |b, i| {
            let (lo, hi) = boxes[i.id as usize];
            (b.0.min(lo), b.1.max(hi))
        })
}

/// Hangs separately built subtrees below `node`.
fn append(node: &mut Node, trees: Vec<(usize, Box3, Vec<Node>)>, out: &mut Vec<Node>) {
    for (k, b, nodes) in trees {
        let base = out.len() as u32;
        node.put(k, b, base, 0);
        out.extend(nodes.into_iter().map(|mut n| {
            for c in 0..4 {
                if n.count[c] == 0 && n.child[c] != NONE {
                    n.child[c] += base;
                }
            }
            n
        }));
    }
}

fn quarters(items: &mut [Item], axis: Option<usize>) -> Vec<Part<'_>> {
    let Some(axis) = axis else {
        return vec![(items, None)];
    };
    let large = items.len() > SERIAL;
    let (l, r) = halve(items, axis);
    fn finish(half: &mut [Item]) -> Vec<Part<'_>> {
        match axis_of(half) {
            None => vec![(half, None)],
            Some(axis) => {
                let (a, b) = halve(half, axis);
                let (x, y) = (axis_of(a), axis_of(b));
                vec![(a, x), (b, y)]
            }
        }
    }
    let (mut l, r) = if large {
        rayon::join(|| finish(l), || finish(r))
    } else {
        (finish(l), finish(r))
    };
    l.extend(r);
    l
}

/// Appends the node over `items`, whose first slot is `slot`, and everything below it.
fn build(
    items: &mut [Item],
    axis: Option<usize>,
    slot: usize,
    boxes: &[Box3],
    out: &mut Vec<Node>,
) -> Box3 {
    let large = items.len() > SERIAL;
    let me = out.len();
    out.push(Node::EMPTY);
    let mut node = Node::EMPTY;
    let mut first = slot;
    let mut below: Vec<(usize, usize, Part)> = Vec::new();
    for (k, (part, axis)) in quarters(items, axis).into_iter().enumerate() {
        let len = part.len();
        if axis.is_none() {
            node.put(k, bounds(part, boxes), first as u32, len as u32);
        } else if large {
            below.push((k, first, (part, axis)));
        } else {
            let child = out.len() as u32;
            let b = build(part, axis, first, boxes, out);
            node.put(k, b, child, 0);
        }
        first += len;
    }
    let trees: Vec<(usize, Box3, Vec<Node>)> = below
        .into_par_iter()
        .map(|(k, first, (part, axis))| {
            let mut nodes = Vec::with_capacity(part.len() / 4 + 4);
            let b = build(part, axis, first, boxes, &mut nodes);
            (k, b, nodes)
        })
        .collect();
    append(&mut node, trees, out);
    out[me] = node;
    node.whole()
}

/// Box tree whose closest query breaks distance ties by the lowest item id.
pub(crate) struct Nearest {
    nodes: Vec<Node>,
    /// Item of every slot; the items of a leaf have slots in a row.
    pub(crate) items: Vec<u32>,
}

/// What a query found: the item, its slot and its squared distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Found {
    pub(crate) id: u32,
    pub(crate) slot: u32,
    pub(crate) d2: f32,
}

impl Found {
    pub(crate) fn nothing(limit: f32) -> Self {
        Self {
            id: NONE,
            slot: NONE,
            d2: limit,
        }
    }
}

impl Nearest {
    pub(crate) fn new(boxes: &[Box3]) -> Self {
        let mut items: Vec<Item> = boxes
            .par_iter()
            .with_min_len(SERIAL)
            .enumerate()
            .map(|(i, (a, b))| Item {
                at: (*a + *b) * 0.5,
                id: i as u32,
            })
            .collect();
        // In the order of a Z-order curve every subtree is a run, found by the first bit in
        // which places differ. Only items in one place are split by their position.
        let (lo, side) = frame(items.iter().map(|i| i.at));
        let mut placed: Vec<(u64, Item)> = items
            .par_iter()
            .with_min_len(SERIAL)
            .map(|i| (place(i.at, lo, side), *i))
            .collect();
        placed.par_sort_unstable_by_key(|(key, i)| (*key, i.id));
        let keys: Vec<u64> = placed.iter().map(|p| p.0).collect();
        items = placed.into_iter().map(|p| p.1).collect();
        let mut nodes = Vec::with_capacity(items.len() / 2 + 1);
        if !items.is_empty() {
            along(&mut items, &keys, 0, boxes, &mut nodes);
        }
        Self {
            nodes,
            items: items.iter().map(|i| i.id).collect(),
        }
    }

    /// Closest item at most as far as `known`, which is what the search starts from.
    /// `dist2(slot, item)` may return infinity to veto an item.
    #[inline]
    pub(crate) fn closest(
        &self,
        p: Vec3,
        known: Found,
        mut dist2: impl FnMut(u32, u32) -> f32,
    ) -> Option<Found> {
        if self.nodes.is_empty() || !p.is_finite() {
            return None;
        }
        let q = [Vec4::splat(p.x), Vec4::splat(p.y), Vec4::splat(p.z)];
        let mut best = known;
        // Three siblings wait per level: 32 levels along the curve, and 2^32 items in one
        // place would take 16 more.
        let mut stack = [(0u32, 0u32, 0.0f32); 150];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let (child, count, d) = stack[sp];
            if d > best.d2 {
                continue;
            }
            if count > 0 {
                for slot in child..child + count {
                    let id = self.items[slot as usize];
                    let d2 = dist2(slot, id);
                    if d2 < best.d2 || (d2 == best.d2 && id < best.id && d2.is_finite()) {
                        best = Found { id, slot, d2 };
                    }
                }
                continue;
            }
            let node = &self.nodes[child as usize];
            let d = node.distance2(&q);
            let base = sp;
            for k in 0..4 {
                if d[k] <= best.d2 && node.child[k] != NONE && sp < stack.len() {
                    // Closest on top.
                    let mut at = sp;
                    while at > base && stack[at - 1].2 < d[k] {
                        stack[at] = stack[at - 1];
                        at -= 1;
                    }
                    stack[at] = (node.child[k], node.count[k], d[k]);
                    sp += 1;
                }
            }
        }
        (best.id != NONE).then_some(best)
    }

    /// Calls `hit` for every item in a leaf whose box is within `sqrt(r2)` of `p` (any order).
    pub(crate) fn within(&self, p: Vec3, r2: f32, mut hit: impl FnMut(u32)) {
        if self.nodes.is_empty() {
            return;
        }
        let q = [Vec4::splat(p.x), Vec4::splat(p.y), Vec4::splat(p.z)];
        let mut stack = vec![0u32];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n as usize];
            let d = node.distance2(&q);
            for k in 0..4 {
                if d[k] > r2 || node.child[k] == NONE {
                    continue;
                }
                let (child, count) = (node.child[k], node.count[k]);
                if count == 0 {
                    stack.push(child);
                } else {
                    let s = child as usize;
                    self.items[s..s + count as usize]
                        .iter()
                        .for_each(|i| hit(*i));
                }
            }
        }
    }
}

/// Spreads the low 21 bits of `v`, two zeros after each.
pub(crate) fn spread(v: u32) -> u64 {
    let mut v = u64::from(v & 0x1f_ffff);
    v = (v | v << 32) & 0x001f_0000_0000_ffff;
    v = (v | v << 16) & 0x001f_0000_ff00_00ff;
    v = (v | v << 8) & 0x100f_00f0_0f00_f00f;
    v = (v | v << 4) & 0x10c3_0c30_c30c_30c3;
    (v | v << 2) & 0x1249_2492_4924_9249
}

/// Numbers of the points along a Z-order curve through their box. Points without a finite
/// position come somewhere.
pub(crate) fn along_curve(pos: &[Vec3]) -> Vec<u32> {
    let (lo, side) = frame(pos.iter().copied());
    let mut keys: Vec<u64> = pos
        .par_iter()
        .with_min_len(SERIAL)
        .enumerate()
        // 33 bits of place, 31 bits of number.
        .map(|(i, p)| place(*p, lo, side) >> 30 << 31 | (i as u64 & 0x7fff_ffff))
        .collect();
    keys.par_sort_unstable();
    keys.par_iter()
        .with_min_len(SERIAL)
        .map(|k| (*k & 0x7fff_ffff) as u32)
        .collect()
}

/// `f(point, state)` for every point, called along [`along_curve`] so that `state` holds what
/// the call for a nearby point left there. Results are in point order.
pub(crate) fn map_along_curve<T: Send + Sync + Clone, S: Default>(
    pos: &[Vec3],
    f: impl Fn(usize, &mut S) -> T + Sync,
) -> Vec<T> {
    if pos.len() < 64 {
        let mut state = S::default();
        return (0..pos.len()).map(|i| f(i, &mut state)).collect();
    }
    let order = along_curve(pos);
    let parts: Vec<Vec<T>> = order
        .par_chunks(1024)
        .map(|run| {
            let mut state = S::default();
            run.iter().map(|i| f(*i as usize, &mut state)).collect()
        })
        .collect();
    let mut place = vec![0u32; order.len()];
    for (k, i) in order.iter().enumerate() {
        place[*i as usize] = k as u32;
    }
    place
        .par_iter()
        .with_min_len(SERIAL)
        .map(|k| parts[*k as usize / 1024][*k as usize % 1024].clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remesh::closest_on_tri;
    use crate::sop_kit::{hash2, unit};

    #[test]
    fn closest_matches_brute_force_with_and_without_a_start() {
        for (n, thin) in [
            (0, 1.0),
            (1, 1.0),
            (4, 1.0),
            (5, 1.0),
            (900, 1.0),
            (900, 0.0),
        ] {
            let u = |k: u64, i: u64| unit(hash2(k, i)) as f32;
            let tris: Vec<[Vec3; 3]> = (0..n)
                .map(|i| {
                    // Every tenth triangle repeats an earlier one: ties go to the lowest id.
                    let i = if i % 10 == 9 { i / 2 } else { i };
                    let at = Vec3::new(u(1, i), u(2, i) * thin, u(3, i));
                    [0, 3, 6].map(|k| {
                        at + 0.05 * Vec3::new(u(4 + k, i), u(5 + k, i) * thin, u(6 + k, i))
                    })
                })
                .collect();
            let boxes: Vec<Box3> = tris
                .iter()
                .map(|[a, b, c]| (a.min(*b).min(*c), a.max(*b).max(*c)))
                .collect();
            let tree = Nearest::new(&boxes);
            let mut ids = tree.items.clone();
            ids.sort_unstable();
            assert!(ids.iter().copied().eq(0..n as u32));
            for i in 0..400u64 {
                let p = Vec3::new(u(20, i), u(21, i) - 0.5, u(22, i)) * 1.4;
                let d = |t: u32| {
                    let [a, b, c] = tris[t as usize];
                    closest_on_tri(p, a, b, c).0.distance_squared(p)
                };
                let want = (0..n as u32)
                    .map(|t| (d(t), t))
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let free = tree.closest(p, Found::nothing(f32::INFINITY), |_, t| d(t));
                assert_eq!(free.map(|f| (f.d2, f.id)), want);
                if n > 0 {
                    let known = (i % n) as u32;
                    let slot = tree.items.iter().position(|t| *t == known).unwrap() as u32;
                    let start = Found {
                        id: known,
                        slot,
                        d2: d(known),
                    };
                    assert_eq!(tree.closest(p, start, |_, t| d(t)), free);
                }
            }
        }
    }

    #[test]
    fn curve_visits_every_point_once_and_keeps_neighbours_together() {
        let pos: Vec<Vec3> = (0..5000u64)
            .map(|i| Vec3::new(unit(hash2(1, i)) as f32, unit(hash2(2, i)) as f32, 3.0))
            .chain([Vec3::NAN, Vec3::INFINITY])
            .collect();
        let order = along_curve(&pos);
        let mut all = order.clone();
        all.sort_unstable();
        assert!(all.iter().copied().eq(0..5002));
        let far: f32 = order
            .windows(2)
            .map(|w| pos[w[0] as usize].distance(pos[w[1] as usize]))
            .filter(|d| d.is_finite())
            .sum();
        assert!(far / 5000.0 < 0.04, "{}", far / 5000.0);
        let twice = map_along_curve(&pos, |i, seen: &mut usize| {
            *seen += 1;
            i * 2
        });
        assert!(twice.iter().enumerate().all(|(i, v)| *v == 2 * i));
    }
}
