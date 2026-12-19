//! Port of `src/scene/wrack.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! driftwood, dry palm fronds and weed along the upper swash, swept as closed
//! cross sections along bent spines, plus their contact in the shore layer.

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::needless_range_loop)]
use super::js_math::{cos, fround, pow, sin, Lcg};
use super::pebbles::{shore_contact, ContactFootprint, Tile, TiledMesh, CONTACT_SIZE};
use super::terrain::geometry::compute_vertex_normals;
use std::f64::consts::PI;

/// `heightAt(x, z)` of the rendered terrain.
pub type HeightAt<'a> = &'a dyn Fn(f64, f64) -> f64;

const TAU: f64 = 2.0 * PI;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Weed,
    Wood,
    Palm,
}

/// `strand`: `[kind, x, z, bearing, length]`.
const STRAND: [(Kind, f64, f64, f64, f64); 19] = [
    (Kind::Weed, -36.50, 131.90, 0.34, 0.32),
    (Kind::Wood, -32.42, 130.16, 0.85, 0.65),
    (Kind::Weed, -31.88, 131.19, -0.27, 0.44),
    (Kind::Weed, -30.77, 131.39, 2.77, 0.23),
    (Kind::Palm, -27.06, 130.46, -0.48, 0.62),
    (Kind::Weed, -25.93, 131.53, 0.42, 0.31),
    (Kind::Wood, -24.27, 130.62, 2.61, 0.53),
    (Kind::Weed, -23.94, 131.62, -0.34, 0.45),
    (Kind::Weed, -20.13, 132.58, 3.06, 0.33),
    (Kind::Palm, -18.09, 131.42, 0.71, 0.46),
    (Kind::Weed, -16.17, 133.71, -0.81, 0.45),
    (Kind::Wood, -14.11, 133.77, 2.85, 0.39),
    (Kind::Palm, -12.98, 132.23, 2.92, 0.57),
    (Kind::Weed, -11.56, 133.07, -0.96, 0.38),
    (Kind::Wood, -10.28, 131.68, 0.63, 0.62),
    (Kind::Weed, -9.19, 131.86, -1.14, 0.26),
    (Kind::Weed, -5.88, 130.06, 2.87, 0.41),
    (Kind::Wood, -2.37, 129.39, -0.25, 0.38),
    (Kind::Weed, 3.46, 129.09, 0.36, 0.29),
];

const WOOD: [f64; 3] = [0.30, 0.197, 0.105];
const STRAW: [f64; 3] = [0.32, 0.163, 0.042];
const OLIVE: [f64; 3] = [0.09, 0.098, 0.024];
const AMBER: [f64; 3] = [0.145, 0.078, 0.019];

struct Joint {
    x: f64,
    z: f64,
    a: f64,
}

struct Builder<'a, 'f> {
    height_at: HeightAt<'a>,
    shore: Option<&'f mut [f32]>,
    rand: Lcg,
    points: Vec<f64>,
    rgb: Vec<f64>,
    faces: Vec<u32>,
    tiles: Vec<Tile>,
}

impl Builder<'_, '_> {
    /// `vertex(x, z, rise, color, light)`: on the rendered terrain.
    fn vertex(&mut self, x: f64, z: f64, rise: f64, color: [f64; 3], light: f64) -> u32 {
        let x = fround(x);
        let z = fround(z);
        let y = fround((self.height_at)(x, z) + rise);
        let index = self.points.len() / 3;
        self.points.extend([x, y, z]);
        let light = light * (0.48 + 0.52 * 1f64.min(0f64.max(rise) / 0.009));
        let tile = self.tiles.last_mut().unwrap();
        for d in 0..3 {
            let v = self.points[index * 3 + d];
            tile.bounds[d] = tile.bounds[d].min(v);
            tile.bounds[d + 3] = tile.bounds[d + 3].max(v);
            self.rgb.push(color[d] * light);
        }
        index as u32
    }

    /// `sweep(x, z, bearing, length, radius, rings, turn, kink, color, blade = false)`.
    #[allow(clippy::too_many_arguments)]
    fn sweep(&mut self, mut x: f64, mut z: f64, bearing: f64, length: f64, radius: f64, rings: usize, turn: f64, kink: f64, color: [f64; 3], blade: bool) -> Vec<Joint> {
        let sides: u32 = if blade { 6 } else { 8 };
        let phase = TAU * self.rand.next();
        let tint = 0.94 + self.rand.vary(0.22);
        let mut joints = Vec::with_capacity(rings);
        let start = self.vertex(x, z, -0.001, color, 0.29);
        let arch = if blade { length * (0.037 + self.rand.vary(0.024)) } else { 0.0 };
        let twist = self.rand.vary(0.55);
        let step = length / (rings as f64 + 0.5);
        for i in 0..rings {
            let t = (i as f64 + 0.5) / rings as f64;
            let a = bearing + turn * t + kink * sin(TAU * t + phase);
            let distance = if i != 0 { step } else { step * 0.5 };
            let dx = cos(a);
            let dz = sin(a);
            x += dx * distance;
            z += dz * distance;
            joints.push(Joint { x, z, a });
            let arc = sin(PI * t);
            let width = radius
                * (if blade { pow(arc, if color == STRAW { 0.65 } else { 0.85 }) } else { 1.0 - 0.53 * t })
                * (1.0 + self.rand.vary(0.12));
            let height = if blade { 0.26 * width } else { width * 0.83 };
            let roll = if blade { twist * sin(TAU * t + phase) } else { 0.0 };
            let rise = if blade {
                height * 0.82 + arch * arc * (0.5 + 0.5 * sin(8.0 * t + phase))
            } else {
                height * (0.65 + 0.24 * sin(10.0 * t + phase))
            };
            if let Some(shore) = self.shore.as_deref_mut() {
                let lip = 0.007 + 0.82 * width;
                let r = lip.max(0.53 * step + 0.45 * lip);
                shore_contact(shore, ContactFootprint { x, z, r, width: lip, cos: dx, sin: dz });
            }
            let light = tint * (0.72 + 0.37 * t + self.rand.vary(0.07));
            let ring = (self.points.len() / 3) as u32;
            for j in 0..sides {
                let angle = TAU * j as f64 / sides as f64 + if blade { PI / 6.0 } else { 0.0 };
                let u = cos(angle);
                let v = sin(angle);
                let lateral = width * u * if blade { 1.15 } else { 1.0 + 0.09 * sin(3.0 * angle + phase) };
                let shade = if blade {
                    if j == 1 { 1.32 } else { 0.63 + v * 0.25 }
                } else {
                    0.84 + 0.26 * v + 0.16 * sin(3.0 * angle + phase)
                };
                self.vertex(x - dz * lateral, z + dx * lateral, rise + v * height + lateral * roll, color, shade * light);
                let p = ring + j;
                let q = ring + (j + 1) % sides;
                if i == 0 {
                    self.faces.extend([start, p, q]);
                } else {
                    self.faces.extend([p - sides, p, q - sides, q - sides, p, q]);
                }
            }
        }
        let a = joints[rings - 1].a;
        let end = self.vertex(x + cos(a) * step, z + sin(a) * step, if blade { -0.0006 } else { radius * 0.35 }, color, tint * 1.16);
        for i in 0..sides {
            self.faces.extend([end, end - sides + (i + 1) % sides, end - sides + i]);
        }
        joints
    }

    fn palm(&mut self, x: f64, z: f64, a: f64, length: f64) {
        let turn = self.rand.vary(0.54);
        let spine = self.sweep(x, z, a, length, 0.015, 14, turn, 0.06, STRAW, false);
        for (i, joint) in spine.iter().enumerate().skip(1) {
            for side in [-1.0f64, 1.0] {
                if self.rand.next() < (if side > 0.0 { 0.22 } else { 0.51 }) {
                    continue;
                }
                let span = length * (0.65 - 0.023 * i as f64) * (0.93 + self.rand.vary(0.29));
                let bearing = joint.a + side * (1.15 + self.rand.vary(0.2));
                let radius = 0.017 + self.rand.vary(0.005);
                let turn = -side * (0.63 + self.rand.vary(0.31));
                self.sweep(joint.x, joint.z, bearing, span, radius, 7, turn, 0.14, STRAW, true);
            }
        }
    }

    fn weed(&mut self, x: f64, z: f64, a: f64, length: f64) {
        for _ in 0..3 {
            let color = if self.rand.next() < 0.52 { AMBER } else { OLIVE };
            let sx = x + self.rand.vary(0.044);
            let sz = z + self.rand.vary(0.046);
            let bearing = a + self.rand.vary(0.93);
            let len = length * (0.88 + self.rand.vary(0.26));
            let turn = self.rand.vary(1.25);
            let stem = self.sweep(sx, sz, bearing, len, 0.008, 9, turn, 0.55, color, false);
            for (j, joint) in stem.iter().enumerate().skip(1) {
                if self.rand.next() < 0.38 {
                    continue;
                }
                let side = if j % 2 == 1 { -1.0 } else { 1.0 };
                let span = length * (0.34 + self.rand.vary(0.12));
                let bearing = joint.a + side * (0.93 + self.rand.vary(0.42));
                let turn = -side * (0.5 + self.rand.vary(0.38));
                self.sweep(joint.x, joint.z, bearing, span, span * 0.136, 6, turn, 0.39, color, true);
            }
        }
    }

    fn driftwood(&mut self, x: f64, z: f64, a: f64, length: f64) {
        let turn = self.rand.vary(0.7);
        let stick = self.sweep(x, z, a, length, 0.048 * length, 11, turn, 0.23, WOOD, false);
        for i in [2usize, 5, 7] {
            let joint = &stick[i];
            let side = if i == 5 { -1.0 } else { 1.0 };
            let span = length * (0.29 + self.rand.vary(0.16));
            let bearing = joint.a + side * (0.86 + self.rand.vary(0.31));
            self.sweep(joint.x, joint.z, bearing, span, 0.019 * length, 5, -side * 0.27, 0.25, WOOD, false);
        }
    }
}

/// `buildWrack(heightAt, rockField = null)`: the strand-line debris mesh.
/// When `rock_field` has five 256² RGBA layers, layer 4 receives the contact.
pub fn build_wrack(height_at: HeightAt, rock_field: Option<&mut [f32]>) -> TiledMesh {
    let layer_size = CONTACT_SIZE * CONTACT_SIZE * 4;
    let shore = rock_field.filter(|f| f.len() == 5 * layer_size).map(|f| &mut f[4 * layer_size..]);
    let mut b = Builder { height_at, shore, rand: Lcg::new(0x21937), points: Vec::new(), rgb: Vec::new(), faces: Vec::new(), tiles: Vec::new() };
    let mut cell: Option<f64> = None;
    for (kind, x, z, a, length) in STRAND {
        if cell != Some((x / 8.0).floor()) {
            cell = Some((x / 8.0).floor());
            b.tiles.push(Tile {
                first_index: b.faces.len() as u32,
                index_count: 0,
                bounds: [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
            });
        }
        match kind {
            Kind::Wood => b.driftwood(x, z, a, length),
            Kind::Palm => b.palm(x, z, a, length),
            Kind::Weed => b.weed(x, z, a, length),
        }
        let len = b.faces.len() as u32;
        let tile = b.tiles.last_mut().unwrap();
        tile.index_count = len - tile.first_index;
    }
    let positions: Vec<f32> = b.points.iter().map(|&v| v as f32).collect();
    let normals = compute_vertex_normals(&positions, &b.faces, false);
    TiledMesh { positions, colors: b.rgb.iter().map(|&v| v as f32).collect(), normals, indices: b.faces, tiles: b.tiles }
}
