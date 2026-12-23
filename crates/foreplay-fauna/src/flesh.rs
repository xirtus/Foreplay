//! From flesh on bones to one closed, skinned skin.

use crate::coat::{Spot, noise};
use crate::plan::{Flesh, Plan, bone};
use bevy_math::{Quat, UVec3, Vec3, uvec3, vec3};

#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub pos: Vec3,
    pub normal: Vec3,
    /// Linear colour.
    pub colour: Vec3,
    pub rough: f32,
    /// Length of the hair here, in metres; 0 where there is none.
    pub hair: f32,
    /// Which way the hair lies, along the skin.
    pub grain: Vec3,
    pub bones: [u8; 4],
    pub weights: [f32; 4],
}

/// A grown animal at rest, ready to be skinned.
#[derive(Clone, Debug, Default)]
pub struct Body {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Where each bone starts at rest. A posed bone is a turn and a new start:
    /// a point goes to `start + turn * (point - rest)`.
    pub rest: Vec<Vec3>,
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

impl Flesh {
    fn distance(&self, p: Vec3) -> f32 {
        let ab = self.b - self.a;
        let t = ((p - self.a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
        let r = self.ra + (self.rb - self.ra) * t;
        let v = p - (self.a + ab * t);
        let round = vec3(v.x / self.wide, v.y, v.z).length();
        if round < 1e-6 {
            return -r * self.wide.min(1.0);
        }
        (round - r) * (v.length() / round)
    }
}

fn field(flesh: &[Flesh], p: Vec3) -> f32 {
    flesh
        .iter()
        .fold(1.0, |d, f| smin(d, f.distance(p), f.soft))
}

fn slope(flesh: &[Flesh], p: Vec3) -> Vec3 {
    let e = 0.0015;
    let d = |v: Vec3| field(flesh, p + v * e) - field(flesh, p - v * e);
    vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)) / (2.0 * e)
}

const BLOCK: usize = 8;

/// Surface nets: one vertex in every cell the skin passes through.
struct Net {
    size: [usize; 3],
    low: Vec3,
    cell: f32,
    value: Vec<f32>,
}

impl Net {
    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.size[0] * (y + self.size[1] * z)
    }

    fn sample(flesh: &[Flesh], cell: f32) -> Self {
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        for f in flesh {
            let r = Vec3::splat(f.ra.max(f.rb) * f.wide.max(1.0) + cell * 3.0);
            low = low.min(f.a.min(f.b) - r);
            high = high.max(f.a.max(f.b) + r);
        }
        let blocks = ((high - low) / (cell * BLOCK as f32)).ceil().as_uvec3();
        let size = [blocks.x, blocks.y, blocks.z].map(|n| n as usize * BLOCK + 1);
        let mut net = Self {
            size,
            low,
            cell,
            value: vec![1.0; size[0] * size[1] * size[2]],
        };
        let reach = cell * BLOCK as f32 * 0.5 * 3f32.sqrt() * 1.35;
        let mut near = Vec::new();
        for b in 0..blocks.element_product() {
            let at = uvec3(
                b % blocks.x,
                b / blocks.x % blocks.y,
                b / blocks.x / blocks.y,
            );
            let middle = low + (at.as_vec3() + 0.5) * cell * BLOCK as f32;
            let d = field(flesh, middle);
            near.clear();
            if d.abs() < reach {
                near.extend(
                    flesh
                        .iter()
                        .filter(|f| f.distance(middle) < reach + f.soft + 0.07)
                        .copied(),
                );
            }
            net.fill(at, &near, d);
        }
        net
    }

    fn fill(&mut self, block: UVec3, near: &[Flesh], middle: f32) {
        let from = block.to_array().map(|n| n as usize * BLOCK);
        for z in from[2]..=from[2] + BLOCK {
            for y in from[1]..=from[1] + BLOCK {
                for x in from[0]..=from[0] + BLOCK {
                    let i = self.index(x, y, z);
                    if near.is_empty() {
                        // An edge shared with a block that measured it keeps that.
                        if self.value[i] == 1.0 {
                            self.value[i] = middle;
                        }
                    } else {
                        let p = self.low + vec3(x as f32, y as f32, z as f32) * self.cell;
                        self.value[i] = field(near, p);
                    }
                }
            }
        }
    }

    fn skin(&self) -> (Vec<Vec3>, Vec<u32>) {
        let [nx, ny, nz] = self.size;
        let mut id = vec![u32::MAX; self.value.len()];
        let (mut points, mut indices) = (Vec::new(), Vec::new());
        for z in 0..nz - 1 {
            for y in 0..ny - 1 {
                for x in 0..nx - 1 {
                    let corner = |k: usize| {
                        let o = [k & 1, k >> 1 & 1, k >> 2];
                        let v = self.value[self.index(x + o[0], y + o[1], z + o[2])];
                        (v, vec3(o[0] as f32, o[1] as f32, o[2] as f32))
                    };
                    let (mut sum, mut n) = (Vec3::ZERO, 0.0);
                    for a in 0..8usize {
                        for axis in [1, 2, 4] {
                            if a & axis != 0 {
                                continue;
                            }
                            let ((va, pa), (vb, pb)) = (corner(a), corner(a | axis));
                            if (va < 0.0) != (vb < 0.0) {
                                sum += pa.lerp(pb, va / (va - vb));
                                n += 1.0;
                            }
                        }
                    }
                    if n > 0.0 {
                        id[self.index(x, y, z)] = points.len() as u32;
                        let at = vec3(x as f32, y as f32, z as f32) + sum / n;
                        points.push(self.low + at * self.cell);
                    }
                }
            }
        }
        let step = [1, nx, nx * ny];
        for z in 1..nz - 1 {
            for y in 1..ny - 1 {
                for x in 1..nx - 1 {
                    let i = self.index(x, y, z);
                    let inside = self.value[i] < 0.0;
                    for axis in 0..3 {
                        if inside == (self.value[i + step[axis]] < 0.0) {
                            continue;
                        }
                        let (u, v) = (step[(axis + 1) % 3], step[(axis + 2) % 3]);
                        let q = [id[i - u - v], id[i - v], id[i], id[i - u]];
                        let q = if inside { q } else { [q[3], q[2], q[1], q[0]] };
                        indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
                    }
                }
            }
        }
        (points, indices)
    }
}

/// Along the skin, towards `way`.
fn lie(way: Vec3, n: Vec3) -> Vec3 {
    (way - n * way.dot(n))
        .try_normalize()
        .unwrap_or(n.any_orthonormal_vector())
}

impl Plan {
    /// Grow the animal. `cell` is the size of its smallest detail in metres:
    /// 0.005 for a close look, 0.02 for one across a meadow.
    pub fn grow(&self, cell: f32) -> Body {
        let mut body = Body {
            rest: self.bones.iter().map(|b| b.head).collect(),
            ..Default::default()
        };
        let (points, indices) = Net::sample(&self.flesh, cell).skin();
        body.indices = indices;
        for mut p in points {
            let mut n = Vec3::Y;
            for _ in 0..2 {
                n = slope(&self.flesh, p);
                p -= n * (field(&self.flesh, p) / n.length_squared().max(0.25)).clamp(-cell, cell);
            }
            body.vertices.push(self.dress(p, n.normalize_or(Vec3::Y)));
        }
        let fine = (0.004 / cell).clamp(0.15, 1.0);
        for (side, id) in [(1.0, bone::EAR_L), (-1.0, bone::EAR_R)] {
            self.ear(&mut body, side, id, fine);
        }
        for eye in self.eyes {
            self.eye(&mut body, eye, fine);
        }
        for branch in &self.antlers {
            self.antler(&mut body, branch, fine);
        }
        body
    }

    /// Bones, colour and hair for a point on the skin.
    fn dress(&self, pos: Vec3, normal: Vec3) -> Vertex {
        // The nearest bones share a point, softly.
        let mut pull = vec![0.0f32; self.bones.len()];
        let gaps: Vec<f32> = self.flesh.iter().map(|f| f.distance(pos)).collect();
        let least = gaps.iter().copied().fold(f32::MAX, f32::min);
        let mut on = (f32::MAX, 0);
        for (f, &d) in self.flesh.iter().zip(&gaps) {
            let give = 0.004 * self.skin.size + 0.22 * f.ra.max(f.rb);
            let w = (-(d - least) / give).exp();
            pull[f.bone] = pull[f.bone].max(w);
            if d < on.0 {
                on = (d, f.bone);
            }
        }
        let mut order: Vec<usize> = (0..pull.len()).collect();
        order.sort_by(|&a, &b| pull[b].total_cmp(&pull[a]));
        let total: f32 = order[..4].iter().map(|&i| pull[i]).sum();
        let bones = [0, 1, 2, 3].map(|i| order[i] as u8);
        let weights = [0, 1, 2, 3].map(|i| pull[order[i]] / total);

        let way: Vec3 = bones
            .iter()
            .zip(weights)
            .map(|(&b, w)| self.hair_way(b as usize) * w)
            .sum();
        let Spot {
            colour,
            hair,
            rough,
        } = self.skin.at(pos, normal, on.1, &self.bones);
        Vertex {
            pos,
            normal,
            colour,
            rough,
            hair,
            grain: lie(way, normal),
            bones,
            weights,
        }
    }

    /// Hair lies from the nose back, down the neck, and down the legs.
    fn hair_way(&self, id: usize) -> Vec3 {
        let b = self.bones[id];
        let along = (b.tail - b.head).normalize_or(Vec3::NEG_Y);
        match id {
            bone::PELVIS => vec3(0.0, -0.55, -0.85),
            bone::LOIN | bone::CHEST => vec3(0.0, -0.45, -0.9),
            bone::NECK | bone::NAPE | bone::HEAD => -along,
            _ if self
                .legs
                .iter()
                .any(|l| l.blade == Some(id) || l.upper == id) =>
            {
                vec3(0.0, -0.8, -0.6)
            }
            _ => along,
        }
    }

    fn sheet(
        body: &mut Body,
        across: usize,
        along: usize,
        flip: bool,
        at: impl Fn(f32, f32) -> Vertex,
    ) {
        let base = body.vertices.len() as u32;
        for j in 0..=along {
            for i in 0..=across {
                body.vertices
                    .push(at(i as f32 / across as f32, j as f32 / along as f32));
            }
        }
        let row = across as u32 + 1;
        for j in 0..along as u32 {
            for i in 0..across as u32 {
                let a = base + j * row + i;
                let (b, c, d) = (a + 1, a + row, a + row + 1);
                let t = if flip {
                    [a, c, b, b, c, d]
                } else {
                    [a, b, c, b, d, c]
                };
                body.indices.extend(t);
            }
        }
    }

    /// A deer's ear is a leaf rolled into a cup.
    fn ear(&self, body: &mut Body, side: f32, id: usize, fine: f32) {
        let b = self.bones[id];
        let axis = b.tail - b.head;
        let (tall, up) = (axis.length(), axis.normalize());
        let open = lie(vec3(side * 0.55, 0.0, 1.0), up);
        let across = up.cross(open);
        let k = self.skin.size;
        let place = |v: f32, u: f32, thick: f32| {
            let leaf = (std::f32::consts::PI * (0.13 + 0.87 * u.powf(0.85)))
                .sin()
                .max(0.0)
                .powf(0.62);
            let r = (0.031 * leaf + 0.0012) * k;
            let a = v * (2.35 + (1.15 - 2.35) * u);
            let bend = open * (-0.012 * k * u * u);
            let round = -open * a.cos() + across * a.sin();
            b.head + up * tall * (u - 0.06) + bend + open * r * 0.6 + round * (r + thick * leaf)
        };
        for inside in [false, true] {
            let thick = if inside { 0.0 } else { 0.0022 * k };
            let (nx, ny) = ((22.0 * fine) as usize + 4, (30.0 * fine) as usize + 4);
            Self::sheet(body, nx, ny, inside, |s, u| {
                let v = s * 2.0 - 1.0;
                let e = 0.01;
                let pos = place(v, u, thick);
                let du = place(v, (u + e).min(1.0), thick) - place(v, (u - e).max(0.0), thick);
                let dv = place(v + e, u, thick) - place(v - e, u, thick);
                let n = dv.cross(du).normalize_or(-open) * if inside { -1.0 } else { 1.0 };
                let spot = self.skin.ear(v, u, inside);
                Vertex {
                    pos,
                    normal: n,
                    colour: spot.colour * (1.0 + 0.2 * noise(pos * 60.0 / k, self.seed)),
                    rough: spot.rough,
                    hair: spot.hair,
                    grain: lie(if inside { up - across * v } else { up }, n),
                    bones: [id as u8, bone::HEAD as u8, 0, 0],
                    weights: if u < 0.1 {
                        [0.5 + u * 5.0, 0.5 - u * 5.0, 0.0, 0.0]
                    } else {
                        [1.0, 0.0, 0.0, 0.0]
                    },
                }
            });
        }
    }

    fn eye(&self, body: &mut Body, at: Vec3, fine: f32) {
        let n = (20.0 * fine) as usize + 6;
        Self::sheet(body, n * 2, n, false, |u, v| {
            let (a, b) = (u * std::f32::consts::TAU, (v - 0.5) * std::f32::consts::PI);
            let d = vec3(a.cos() * b.cos(), b.sin(), -a.sin() * b.cos());
            Vertex {
                pos: at + d * self.eye_radius,
                normal: d,
                colour: vec3(0.012, 0.007, 0.004),
                rough: 0.04,
                hair: 0.0,
                grain: Vec3::Y,
                bones: [bone::HEAD as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            }
        });
    }

    fn antler(&self, body: &mut Body, path: &[(Vec3, f32)], fine: f32) {
        let last = path.len() - 1;
        let way = |i: usize| {
            (path[(i + 1).min(last)].0 - path[i.saturating_sub(1)].0).normalize_or(Vec3::Y)
        };
        // One frame carried along the branch, so that it does not twist.
        let mut frames = Vec::new();
        let mut side = way(0).any_orthonormal_vector();
        for i in 0..=last {
            let w = way(i);
            side = Quat::from_rotation_arc(if i == 0 { w } else { way(i - 1) }, w) * side;
            side = lie(side, w);
            frames.push((side, w.cross(side)));
        }
        let rings = last.max(8) * 2;
        Self::sheet(body, (12.0 * fine) as usize + 5, rings, false, |u, v| {
            let f = v * last as f32;
            let i = (f as usize).min(last - 1);
            let t = f - i as f32;
            let c = path[i].0.lerp(path[i + 1].0, t);
            let r = path[i].1 + (path[i + 1].1 - path[i].1) * t;
            let a = u * std::f32::consts::TAU;
            let d = frames[i].0.lerp(frames[i + 1].0, t) * a.cos()
                + frames[i].1.lerp(frames[i + 1].1, t) * a.sin();
            // Beaded and grooved, worn smooth and pale at the tips.
            let old = 1.0 - (0.0055 / r.max(0.001)).min(1.0);
            let bump = noise(c * 160.0 + d * 2.0, self.seed) * old;
            Vertex {
                pos: c + d * r * (1.0 + 0.16 * bump) * if v > 0.999 { 0.05 } else { 1.0 },
                normal: d.normalize_or(Vec3::Y),
                colour: vec3(0.50, 0.41, 0.29).lerp(
                    vec3(0.15, 0.090, 0.050),
                    (old * 1.6 + 0.35 * bump).clamp(0.0, 1.0),
                ),
                rough: 0.55,
                hair: 0.0,
                grain: Vec3::Y,
                bones: [bone::HEAD as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            }
        });
    }
}

impl Body {
    /// Where a vertex is and faces in this pose, and which way its hair lies.
    pub fn posed(&self, v: &Vertex, pose: &[(Quat, Vec3)]) -> (Vec3, Vec3, Vec3) {
        let (mut p, mut n, mut g) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        for (&b, w) in v.bones.iter().zip(v.weights) {
            if w > 0.0 {
                let (turn, start) = pose[b as usize];
                p += (start + turn * (v.pos - self.rest[b as usize])) * w;
                n += turn * v.normal * w;
                g += turn * v.grain * w;
            }
        }
        (p, n.normalize_or(Vec3::Y), g.normalize_or(Vec3::NEG_Y))
    }
}
