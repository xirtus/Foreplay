// SPDX-License-Identifier: MPL-2.0
//! One mesh for every land plant, and what can be done to any of them after growing.
use crate::rng::{hash2, vnoise};
use bevy_math::{Quat, Vec3};

/// What a vertex belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Tissue {
    /// Bark, cane and twigs.
    Wood,
    /// Green stems and stalks.
    Stem,
    Leaf,
    /// The green leaves right under a flower.
    Sepal,
    /// Petals, and the caps of mushrooms.
    Petal,
    /// The heart of a flower: stamens, discs.
    Heart,
}

impl Tissue {
    pub const ALL: [Self; 6] = [
        Self::Wood,
        Self::Stem,
        Self::Leaf,
        Self::Sepal,
        Self::Petal,
        Self::Heart,
    ];

    /// Part of a flower head.
    const fn blooms(self) -> bool {
        matches!(self, Self::Sepal | Self::Petal | Self::Heart)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Linear, with the shade inside the plant already in it.
    pub color: [f32; 3],
    /// Place on a leaf: from edge to edge -1 to 1, from stalk to tip 0 to 1.
    pub leaf: [f32; 2],
    /// Light that passes through from behind, 0 to 1.
    pub glow: f32,
    pub tissue: Tissue,
}

/// A grown plant with its foot at the origin, y up, in metres. Leaves are seen from both sides.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LandMesh {
    pub vertices: Vec<LandVertex>,
    pub indices: Vec<u32>,
}

/// Pieces that hang together: every leaf, petal and stalk is one.
struct Pieces {
    /// Piece of each vertex.
    of: Vec<u32>,
    /// First vertex of each piece: where it is attached.
    first: Vec<u32>,
}

impl LandMesh {
    #[must_use]
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }

    /// Lowest and highest corner.
    #[must_use]
    pub fn bounds(&self) -> [Vec3; 2] {
        let mut out = [Vec3::MAX, Vec3::MIN];
        for v in &self.vertices {
            let p = Vec3::from(v.position);
            out = [out[0].min(p), out[1].max(p)];
        }
        if self.vertices.is_empty() {
            [Vec3::ZERO; 2]
        } else {
            out
        }
    }

    /// Has the triangles of its wood go round the way their normals say. Leaves are seen from both
    /// sides, but a trunk seen from its back would be lit from the wrong side.
    pub(super) fn turn_wood_out(&mut self) {
        let v = &self.vertices;
        for t in self.indices.chunks_exact_mut(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| &v[i as usize]);
            if a.tissue != Tissue::Wood {
                continue;
            }
            let at = Vec3::from(a.position);
            let face = (Vec3::from(b.position) - at).cross(Vec3::from(c.position) - at);
            let n = Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal);
            if face.dot(n) < 0.0 {
                t.swap(1, 2);
            }
        }
    }

    /// Takes in another plant, turned by `yaw` and moved.
    pub(super) fn join(&mut self, other: &Self, yaw: f32, scale: f32, to: Vec3) {
        let base = self.vertices.len() as u32;
        let turn = Quat::from_rotation_y(yaw);
        self.vertices
            .extend(other.vertices.iter().map(|v| LandVertex {
                position: (turn * Vec3::from(v.position) * scale + to).to_array(),
                normal: (turn * Vec3::from(v.normal)).to_array(),
                ..*v
            }));
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    fn pieces(&self) -> Pieces {
        let mut up: Vec<u32> = (0..self.vertices.len() as u32).collect();
        fn root(up: &mut [u32], mut i: u32) -> u32 {
            while up[i as usize] != i {
                up[i as usize] = up[up[i as usize] as usize];
                i = up[i as usize];
            }
            i
        }
        for t in self.indices.chunks_exact(3) {
            let a = root(&mut up, t[0]);
            for &other in &t[1..] {
                let (a, b) = (root(&mut up, a), root(&mut up, other));
                // the lowest vertex stands for the piece
                up[a.max(b) as usize] = a.min(b);
            }
        }
        let mut name = vec![u32::MAX; up.len()];
        let (mut of, mut first) = (Vec::with_capacity(up.len()), Vec::new());
        for i in 0..up.len() as u32 {
            let r = root(&mut up, i) as usize;
            if name[r] == u32::MAX {
                name[r] = first.len() as u32;
                first.push(i);
            }
            of.push(name[r]);
        }
        Pieces { of, first }
    }

    /// Makes every leaf `by` times as large from its stalk on.
    pub(super) fn size_leaves(&mut self, by: f32) {
        let p = self.pieces();
        let anchors: Vec<Vec3> = p.first.iter().map(|&i| self.at(i)).collect();
        for (v, of) in self.vertices.iter_mut().zip(&p.of) {
            if v.tissue == Tissue::Leaf {
                let a = anchors[*of as usize];
                v.position = (a + (Vec3::from(v.position) - a) * by).to_array();
            }
        }
    }

    /// Makes leaves wider and no longer: it moves the vertices of each row from its middle.
    pub(super) fn widen_leaves(&mut self, by: f32) {
        let p = self.pieces();
        let mut start = 0;
        while start < self.vertices.len() {
            let v = self.vertices[start];
            let mut end = start + 1;
            while end < self.vertices.len()
                && p.of[end] == p.of[start]
                && self.vertices[end].leaf[1] == v.leaf[1]
            {
                end += 1;
            }
            if v.tissue == Tissue::Leaf && end - start > 1 {
                let row = &mut self.vertices[start..end];
                let ends = [row[0], row[row.len() - 1]].map(|v| Vec3::from(v.position));
                let mid = (ends[0] + ends[1]) * 0.5;
                for v in row {
                    let off = Vec3::from(v.position) - mid;
                    // only across, so its arch and ribs stay
                    let across = (ends[1] - ends[0]).normalize_or_zero();
                    v.position = (mid + off + across * off.dot(across) * (by - 1.0)).to_array();
                }
            }
            start = end;
        }
    }

    /// Fewer or more leaves. Fewer takes some away, more puts a second one beside some.
    pub(super) fn count_leaves(&mut self, by: f32) {
        let p = self.pieces();
        let leaf: Vec<bool> = p
            .first
            .iter()
            .map(|&i| self.vertices[i as usize].tissue == Tissue::Leaf)
            .collect();
        // by where it is attached, so that every level of detail loses the same ones
        let dice: Vec<f32> = p
            .first
            .iter()
            .map(|&i| {
                let a = (self.at(i) * 900.0).round().as_ivec3();
                hash2(a.x ^ (a.y << 9), a.z, 77)
            })
            .collect();
        let old = std::mem::take(&mut self.indices);
        let mut twin = vec![u32::MAX; self.vertices.len()];
        for t in old.chunks_exact(3) {
            let of = p.of[t[0] as usize] as usize;
            if !leaf[of] || dice[of] < by {
                self.indices.extend_from_slice(t);
            }
        }
        for copy in 1..by.ceil() as u32 {
            twin.fill(u32::MAX);
            for t in old.chunks_exact(3) {
                let of = p.of[t[0] as usize] as usize;
                if !leaf[of] || dice[of] >= by - copy as f32 {
                    continue;
                }
                let anchor = self.at(p.first[of]);
                let turn = Quat::from_rotation_y((1.1 + 1.6 * dice[of]) * copy as f32)
                    * Quat::from_rotation_x(0.35);
                for &i in t {
                    if twin[i as usize] == u32::MAX {
                        twin[i as usize] = self.vertices.len() as u32;
                        let v = self.vertices[i as usize];
                        self.vertices.push(LandVertex {
                            position: (anchor + turn * (Vec3::from(v.position) - anchor))
                                .to_array(),
                            normal: (turn * Vec3::from(v.normal)).to_array(),
                            ..v
                        });
                    }
                    self.indices.push(twin[i as usize]);
                }
            }
        }
        self.sweep();
    }

    /// Makes every flower head `by` times as large around the end of its stalk.
    pub(super) fn size_heads(&mut self, by: f32) {
        let p = self.pieces();
        // what comes between two stalks in the growing order is one head
        let mut head = vec![u32::MAX; p.first.len()];
        let mut middle: Vec<(Vec3, f32)> = Vec::new();
        let mut open = false;
        for (piece, &i) in p.first.iter().enumerate() {
            let blooms = self.vertices[i as usize].tissue.blooms();
            if blooms {
                if !open {
                    middle.push((Vec3::ZERO, 0.0));
                }
                let m = middle.last_mut().expect("just pushed");
                *m = (m.0 + self.at(i), m.1 + 1.0);
                head[piece] = middle.len() as u32 - 1;
            }
            open = blooms;
        }
        for (v, of) in self.vertices.iter_mut().zip(&p.of) {
            if let Some((sum, n)) = middle.get(head[*of as usize] as usize) {
                let m = *sum / *n;
                v.position = (m + (Vec3::from(v.position) - m) * by).to_array();
            }
        }
    }

    /// Bends the whole plant.
    pub(super) fn bend(&mut self, by: &Field) {
        for v in &mut self.vertices {
            let (p, n) = by.turn(v.position.into(), v.normal.into());
            v.position = p.to_array();
            v.normal = n.to_array();
        }
    }

    /// Leaves out the vertices that no triangle uses.
    fn sweep(&mut self) {
        let mut new = vec![u32::MAX; self.vertices.len()];
        let mut kept = Vec::with_capacity(self.vertices.len());
        for i in &mut self.indices {
            let at = &mut new[*i as usize];
            if *at == u32::MAX {
                *at = kept.len() as u32;
                kept.push(self.vertices[*i as usize]);
            }
            *i = *at;
        }
        self.vertices = kept;
    }

    fn at(&self, i: u32) -> Vec3 {
        self.vertices[i as usize].position.into()
    }
}

/// A smooth bending of space that shapes a plant as a whole: wood, twigs and leaves move together,
/// so nothing comes off and a seed stays the same plant. The foot never moves.
#[derive(Clone, Copy, Debug)]
pub(super) struct Field {
    /// Height and width of the plant before.
    pub high: f32,
    pub wide: f32,
    /// Times as large, and times as wide on top of that.
    pub size: f32,
    pub spread: f32,
    /// Where the crown begins and where it should, as parts of the height.
    pub bare: [f32; 2],
    /// -1 reaches up, 1 weeps.
    pub droop: f32,
    /// Radians at the foot.
    pub lean: f32,
    /// Shaped by the wind, 0 to 1.
    pub wind: f32,
    pub crooked: f32,
    /// Boughs that reach out further here than there, 0 to 1.
    pub lumps: f32,
    /// Where a trunk that should be straight runs, from foot to top.
    pub trunk: [Vec3; 17],
    pub seed: u32,
}

impl Field {
    pub fn new(high: f32, wide: f32, seed: u64) -> Self {
        Self {
            high: high.max(1e-3),
            wide: wide.max(1e-3),
            size: 1.0,
            spread: 1.0,
            bare: [0.0; 2],
            droop: 0.0,
            lean: 0.0,
            wind: 0.0,
            crooked: 0.0,
            lumps: 0.0,
            trunk: [Vec3::ZERO; 17],
            seed: (seed ^ (seed >> 32)) as u32,
        }
    }

    /// Whether it changes anything.
    pub fn still(&self) -> bool {
        self.size == 1.0
            && self.spread == 1.0
            && self.bare[0] == self.bare[1]
            && self.droop == 0.0
            && self.lean == 0.0
            && self.wind == 0.0
            && self.crooked == 0.0
            && self.lumps == 0.0
    }

    pub fn at(&self, p: Vec3) -> Vec3 {
        let (h, r) = (self.high, self.wide);
        let mut q = p;
        if self.trunk[16] != Vec3::ZERO {
            let t = (p.y / h).clamp(0.0, 0.9999) * 16.0;
            let k = t as usize;
            q -= self.trunk[k].lerp(self.trunk[k + 1], t - k as f32);
        }
        let p = q;
        if self.lumps != 0.0 && p.y > 0.0 {
            // by the side it is on and how high, so a bough moves as one
            let side = Vec3::new(p.x, 0.0, p.z).normalize_or_zero() * (p.x.hypot(p.z) / r).min(1.0);
            let n = |k: f32, row: u32| {
                let up = p.y / h * 1.9 * k;
                vnoise(
                    side.x * k + up + 7.3,
                    side.z * k - up * 0.6 + 3.1,
                    self.seed ^ row,
                )
            };
            let by = (n(1.5, 101) - 0.5) * 0.75 + (n(3.6, 103) - 0.5) * 0.45;
            let grow = 1.0 + self.lumps * by;
            q.x *= grow;
            q.z *= grow;
            q.y *= 1.0 + self.lumps * 0.30 * (n(1.8, 107) - 0.5) * (p.y / h).min(1.0);
        }
        let [was, is] = self.bare;
        if was != is && q.y > 0.0 {
            let t = q.y / h;
            q.y = h * if t < was {
                t * is / was
            } else {
                is + (t - was) * (1.0 - is) / (1.0 - was)
            };
        }
        q.x *= self.spread;
        q.z *= self.spread;
        let out = q.x.hypot(q.z) / (r * self.spread);
        if self.droop != 0.0 && q.y > 0.0 {
            // outer ends sink, and lie closer in; nothing sinks through the ground
            let d = self.droop;
            let drop = d * 0.5 * r.min(h) * self.spread.sqrt() * out * out;
            q.y = if drop > 0.0 {
                q.y * (-drop / q.y).exp()
            } else {
                q.y - drop
            };
            let near = 1.0 / (1.0 + 0.30 * d.abs() * out * out);
            q.x *= near;
            q.z *= near;
        }
        let t = (p.y / h).max(0.0);
        if self.crooked != 0.0 {
            let foot = (t * 4.0).min(1.0);
            let wave = |row: f32, k: u32| (vnoise(t * 4.2, row, self.seed ^ k) - 0.5) * 2.0;
            let far = 0.13 * h.min(r * 4.0) * self.crooked * foot * foot * (3.0 - 2.0 * foot);
            let limb = |k: u32| {
                let s = 7.0 / h;
                (vnoise(p.x * s + 9.1, (p.y + p.z) * s, self.seed ^ k) - 0.5) * out.min(1.0)
            };
            q.x += far * (wave(0.3, 11) + limb(5));
            q.z += far * (wave(7.7, 23) + limb(7));
            q.y += far * 0.5 * limb(9);
        }
        if self.wind != 0.0 {
            // the lee side streams out, the windward side is pushed over the trunk
            let w = self.wind;
            let up = t.min(1.3);
            let against = (-q.x / (r * self.spread)).max(0.0);
            q.x += w * (0.30 * h * up.powf(1.7) + 0.75 * r * self.spread * against * up.min(1.0));
            q.x += w * 0.25 * q.x.max(0.0) * up;
            q.y -= w * h * 0.10 * up * up;
            q.y = q.y.max(p.y.min(0.02 * h));
        }
        if self.lean != 0.0 {
            // it leans at the foot and turns back up to the light
            let (s, c) = self.lean.sin_cos();
            let y = q.y.max(0.0);
            q.x += s * (y - 0.32 * y * y / h);
            q.y = if q.y > 0.0 {
                q.y * (0.35 + 0.65 * c)
            } else {
                q.y
            };
        }
        q * self.size
    }

    /// Moves a point and turns a direction with the surface it stands on.
    pub fn turn(&self, p: Vec3, normal: Vec3) -> (Vec3, Vec3) {
        let a = normal.any_orthonormal_vector();
        let b = normal.cross(a);
        let (q, u, v) = (self.at(p), self.along(p, a), self.along(p, b));
        let n = u.cross(v).normalize_or(normal);
        (q, n)
    }

    /// Where a direction at a point goes. Not a unit vector.
    pub fn along(&self, p: Vec3, dir: Vec3) -> Vec3 {
        let e = self.high * 2e-3;
        (self.at(p + dir * e) - self.at(p - dir * e)) / (2.0 * e)
    }
}

/// How bright a linear colour looks.
pub(super) fn light(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}
