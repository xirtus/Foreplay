// SPDX-License-Identifier: MPL-2.0
//! What everything here is built with: pieces with a finish and a colour, lamps, and a few shapes
//! the shared building kit does not have.
//!
//! Metres, Y up. Along a line, X runs with the track and Z across it.

use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_mesh::triangulate_region;
use foreplay_polyamour::building_model::{BuildingModel, ModelShape, Stuff};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceSet, PieceTag, PieceVertex};
use foreplay_polyamour::building_trim::soft_box;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// How the outside of a piece was finished. [`Stuff`] says what it is made of; this says what
/// one sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Finish {
    /// Glazed ceramic wall tile.
    Tile,
    /// Unglazed or matt mosaic stones.
    Mosaic,
    /// Single stones whose colour is their own.
    Glazed,
    Grout,
    Concrete,
    /// Trodden concrete with gum and scuffs.
    Platform,
    /// Vitreous enamel or fresh gloss paint.
    Enamel,
    /// Car paint: colour under clear lacquer, with road dust low down.
    Lacquer,
    /// Many coats of gloss paint on old steel.
    OldPaint,
    Stainless,
    /// Stainless steel handled every day.
    Polished,
    /// The running face of a rail.
    RailHead,
    /// Rolled steel, bright where wheels or shoes run on it.
    Rail,
    /// Broken stone.
    Ballast,
    /// Black running gear under oil and brake dust.
    Grimy,
    Rust,
    CastIron,
    Rubber,
    /// Moulded glass-fibre seats and panels.
    Moulded,
    /// Speckled floor covering.
    Speckled,
    Glass,
    /// Dark, dusty shop and loft windows.
    OldGlass,
    /// Lamp cover that gives light.
    Lamp,
    Wood,
    /// Railway tie soaked in creosote.
    Creosote,
    Granite,
    Bluestone,
    Brick,
    /// A whole wall of bricks in one piece, for sides nobody comes close to.
    Brickwork,
    Mortar,
    /// Painted iron front of a building.
    IronFront,
    Asphalt,
    /// Paper, card and printed film.
    Print,
    Plaster,
    Cloth,
    Leaf,
    Bark,
    Earth,
    /// Glazed ware in a station that is washed every night.
    Faience,
    /// Polished marble with veins.
    Marble,
    /// Rubbed brass, bronze or nickel, by its colour.
    Brass,
    /// Gold leaf under glass, as in mosaic, and on carvings.
    Gilt,
    /// Rubbed and varnished cabinet wood, grain along the piece's X.
    Varnish,
    /// The same with the grain upright.
    VarnishUp,
    /// Woven cane under lacquer.
    Cane,
    Leather,
    /// Coloured glass with light behind it.
    Jewel,
}

impl Finish {
    #[must_use]
    pub fn stuff(self) -> Stuff {
        match self {
            Self::Tile | Self::Mosaic | Self::Glazed | Self::Faience | Self::Gilt => Stuff::GlazedTile,
            Self::Grout | Self::Mortar => Stuff::Mortar,
            Self::Concrete | Self::Platform => Stuff::Concrete,
            Self::Enamel | Self::OldPaint | Self::Lacquer => Stuff::PaintedSteel,
            Self::Brass => Stuff::Stainless,
            Self::Stainless | Self::Polished => Stuff::Stainless,
            Self::RailHead | Self::Rust | Self::Rail | Self::Grimy => Stuff::Steel,
            Self::CastIron | Self::IronFront => Stuff::CastIron,
            Self::Glass | Self::OldGlass | Self::Lamp | Self::Jewel => Stuff::Glass,
            Self::Wood | Self::Creosote | Self::Varnish | Self::VarnishUp => Stuff::Timber,
            Self::Granite | Self::Bluestone | Self::Ballast | Self::Marble => Stuff::Granite,
            Self::Brick | Self::Brickwork => Stuff::Brick,
            Self::Asphalt => Stuff::Paving,
            Self::Plaster => Stuff::Plaster,
            Self::Earth => Stuff::Earth,
            Self::Leaf | Self::Bark => Stuff::Bark,
            Self::Rubber | Self::Moulded | Self::Speckled | Self::Print | Self::Cloth | Self::Cane | Self::Leather => Stuff::Cloth,
        }
    }
}

/// Finish and linear colour of one piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coat {
    pub finish: Finish,
    pub color: Vec3,
}

#[must_use]
pub fn coat(finish: Finish, r: f32, g: f32, b: f32) -> Coat {
    Coat { finish, color: Vec3::new(r, g, b) }
}

/// A shining rectangle: `half_u` by `half_v` around `center`, giving light to the side of
/// `half_u x half_v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lamp {
    pub center: DVec3,
    pub half_u: DVec3,
    pub half_v: DVec3,
    /// Radiance.
    pub light: Vec3,
}

/// Something built: a [`BuildingModel`], the coat of every piece in it, and its lamps.
#[derive(Clone, Debug, Default)]
pub struct Works {
    pub model: BuildingModel,
    pub coats: Vec<Coat>,
    pub lamps: Vec<Lamp>,
    blocks: HashMap<[i64; 4], u32>,
}

impl Works {
    /// Adds a mesh used once, where it stands.
    pub fn add(&mut self, mesh: PieceMesh, coat: Coat) {
        if self.model.once(mesh, coat.finish.stuff()).is_some() {
            self.coats.push(coat);
        }
    }

    pub fn shape(&mut self, mesh: PieceMesh, finish: Finish) -> u32 {
        self.model.shape(mesh, finish.stuff())
    }

    pub fn put(&mut self, shape: u32, coat: Coat, at: DVec3, turn: DMat3) {
        self.model.place(shape, at, turn, DVec3::ONE);
        self.coats.push(coat);
    }

    pub fn stand(&mut self, shape: u32, coat: Coat, at: DVec3, yaw: f64) {
        self.put(shape, coat, at, DMat3::from_rotation_y(yaw));
    }

    /// Box between two corners with rounded edges; equal boxes share one shape.
    pub fn block(&mut self, lo: DVec3, hi: DVec3, bevel: f64, coat: Coat) {
        self.block_turned((lo + hi) * 0.5, hi - lo, bevel, coat, DMat3::IDENTITY);
    }

    /// Box of `size` around `mid`, turned.
    pub fn block_turned(&mut self, mid: DVec3, size: DVec3, bevel: f64, coat: Coat, turn: DMat3) {
        let size = size.abs();
        let mm = |x: f64| (x * 1e4).round() as i64;
        let key = [mm(size.x), mm(size.y), mm(size.z), mm(bevel)];
        let shape = if let Some(s) = self.blocks.get(&key) {
            *s
        } else {
            let s = self.model.shape(soft_box(-size * 0.5, size * 0.5, bevel), coat.finish.stuff());
            self.blocks.insert(key, s);
            s
        };
        self.put(shape, coat, mid, turn);
    }

    /// Square bar from `a` to `b`, `wide` by `deep`, with `deep` towards `up`.
    pub fn beam(&mut self, a: DVec3, b: DVec3, wide: f64, deep: f64, up: DVec3, coat: Coat) {
        let x = (b - a).normalize_or(DVec3::X);
        let z = x.cross(up).normalize_or(x.any_orthonormal_vector());
        self.block_turned((a + b) * 0.5, DVec3::new(a.distance(b), deep, wide), 0.002, coat, DMat3::from_cols(x, z.cross(x), z));
    }

    /// Pieces laid by the shared brick code (Z up inside, turned here).
    pub fn laid(&mut self, set: PieceSet, brick: impl Fn(PieceTag, f32) -> Coat, behind: Coat) {
        for i in &set.instances {
            self.coats.push(brick(i.tag, i.rand));
        }
        let more = usize::from(!set.backing.indices.is_empty());
        self.model.laid(set, |_| Stuff::Brick, Stuff::Mortar);
        self.coats.extend(std::iter::repeat_n(behind, more));
    }

    /// Adds another work, turned about the vertical and moved.
    pub fn append(&mut self, other: &Self, at: DVec3, yaw: f64) {
        self.model.append(&other.model, at, yaw);
        self.coats.extend_from_slice(&other.coats);
        self.light(other, DMat3::from_rotation_y(yaw), at);
    }

    /// Stands the same work in many places; its shapes are kept once.
    pub fn many(&mut self, other: &Self, places: impl IntoIterator<Item = (DVec3, f64)>) {
        self.set(other, places.into_iter().map(|(at, yaw)| (at, DMat3::from_rotation_y(yaw))));
    }

    /// The same for places that slope or lean.
    pub fn set(&mut self, other: &Self, places: impl IntoIterator<Item = (DVec3, DMat3)>) {
        let first = self.model.shapes.len() as u32;
        self.model.shapes.extend_from_slice(&other.model.shapes);
        for (at, turn) in places {
            for p in &other.model.pieces {
                let c = [0, 1, 2, 3].map(|k| turn * DVec3::new(f64::from(p.m[0][k]), f64::from(p.m[1][k]), f64::from(p.m[2][k])));
                self.model.place(first + p.shape, c[3] + at, DMat3::from_cols(c[0], c[1], c[2]), DVec3::ONE);
            }
            self.coats.extend_from_slice(&other.coats);
            self.light(other, turn, at);
        }
    }

    /// Keeps equal shapes once, wherever they came from.
    pub fn tidy(&mut self) {
        let mut seen: HashMap<u64, Vec<u32>> = HashMap::new();
        let old = std::mem::take(&mut self.model.shapes);
        let mut kept: Vec<ModelShape> = Vec::new();
        let mut now = Vec::with_capacity(old.len());
        for s in old {
            let m = &s.lods[0].mesh;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            m.indices.hash(&mut h);
            m.vertices.iter().for_each(|v| v.pos.map(f32::to_bits).hash(&mut h));
            let same = seen.entry(h.finish()).or_default();
            let twin = same.iter().copied().find(|&k| {
                let o = &kept[k as usize].lods[0].mesh;
                o.indices == m.indices && o.vertices.len() == m.vertices.len() && o.vertices.iter().zip(&m.vertices).all(|(a, b)| a.pos == b.pos && a.normal == b.normal)
            });
            now.push(twin.unwrap_or_else(|| {
                kept.push(s);
                same.push(kept.len() as u32 - 1);
                kept.len() as u32 - 1
            }));
        }
        self.model.shapes = kept;
        self.model.pieces.iter_mut().for_each(|p| p.shape = now[p.shape as usize]);
        self.blocks.values_mut().for_each(|k| *k = now[*k as usize]);
    }

    fn light(&mut self, other: &Self, turn: DMat3, at: DVec3) {
        self.lamps.extend(other.lamps.iter().map(|l| Lamp { center: turn * l.center + at, half_u: turn * l.half_u, half_v: turn * l.half_v, ..*l }));
    }

    /// Glowing panel with its light: `size` along its own X and Z, shining towards `down`.
    pub fn lamp(&mut self, center: DVec3, half_u: DVec3, half_v: DVec3, light: Vec3) {
        let n = half_u.cross(half_v).normalize_or(DVec3::NEG_Y);
        let turn = DMat3::from_cols(half_u.normalize(), n, half_u.normalize().cross(n));
        self.block_turned(center - n * 0.004, DVec3::new(half_u.length() * 2.0, 0.008, half_v.length() * 2.0), 0.001, Coat { finish: Finish::Lamp, color: light }, turn);
        self.lamps.push(Lamp { center: center + n * 0.002, half_u, half_v, light });
    }
}

/// Adds a corner to a mesh.
pub fn vert(m: &mut PieceMesh, p: DVec3, n: DVec3, uv: DVec2) -> u32 {
    m.vertices.push(PieceVertex { pos: p.as_vec3().to_array(), normal: n.normalize_or(DVec3::Y).as_vec3().to_array(), uv: uv.as_vec2().to_array(), edge: 0.3 });
    m.vertices.len() as u32 - 1
}

/// Adds a triangle facing along its corners' normals.
pub fn face(m: &mut PieceMesh, t: [u32; 3]) {
    let v = t.map(|i| m.vertices[i as usize]);
    let p = v.map(|v| Vec3::from(v.pos));
    let n = v.iter().fold(Vec3::ZERO, |s, v| s + Vec3::from(v.normal));
    let c = (p[1] - p[0]).cross(p[2] - p[0]);
    if c.length_squared() > 1e-18 {
        m.indices.extend(if c.dot(n) >= 0.0 { t } else { [t[0], t[2], t[1]] });
    }
}

/// Moves and turns a mesh.
#[must_use]
pub fn moved(mut m: PieceMesh, turn: DMat3, by: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = (turn * DVec3::from(v.pos.map(f64::from)) + by).as_vec3().to_array();
        v.normal = (turn * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
    }
    m
}

/// Sheet or bar with the section `line` in (z, y), running along X from `x0` to `x1`. Corners
/// bending less than 40 degrees are smooth. An open line gives a bare sheet, seen from both
/// sides; a line that ends where it starts gives a closed bar.
#[must_use]
pub fn extrude(line: &[DVec2], x0: f64, x1: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let shut = line.len() > 3 && line[0].distance(line[line.len() - 1]) < 1e-9;
    let n = line.len() - 1;
    let nor = |i: usize| (line[i + 1] - line[i]).normalize_or_zero().perp();
    let mut run = 0.0;
    for i in 0..n {
        let own = nor(i);
        let soft = |j: Option<usize>| j.map(nor).filter(|q| q.dot(own) > 0.766).map_or(own, |q| (q + own).normalize());
        let a = soft(if i > 0 { Some(i - 1) } else { shut.then_some(n - 1) });
        let b = soft(if i + 1 < n { Some(i + 1) } else { shut.then_some(0) });
        let long = line[i].distance(line[i + 1]);
        let id = [(0, x0, a), (0, x1, a), (1, x1, b), (1, x0, b)].map(|(k, x, q)| {
            let p = line[i + k];
            vert(&mut m, DVec3::new(x, p.y, p.x), DVec3::new(0.0, q.y, q.x), DVec2::new(x, run + long * k as f64))
        });
        face(&mut m, [id[0], id[1], id[2]]);
        face(&mut m, [id[0], id[2], id[3]]);
        run += long;
    }
    if shut {
        // ends, turned so that the outline runs counter-clockwise seen from +X
        let mut o: Vec<DVec2> = line[..n].iter().map(|p| DVec2::new(-p.x, p.y)).collect();
        if (0..n).map(|i| o[i].perp_dot(o[(i + 1) % n])).sum::<f64>() < 0.0 {
            o.reverse();
        }
        let tris = triangulate_region(&[o.clone()]);
        for (x, s) in [(x0, -1.0), (x1, 1.0)] {
            let id: Vec<u32> = o.iter().map(|p| vert(&mut m, DVec3::new(x, p.y, -p.x), DVec3::X * s, *p)).collect();
            for t in &tris {
                face(&mut m, t.map(|i| id[i as usize]));
            }
        }
        // closed bars must face outwards whichever way the line runs
        let mid = o.iter().sum::<DVec2>() / n as f64;
        let out: f64 = m.vertices[..n * 4].chunks(4).map(|v| {
            let p = DVec2::new(-f64::from(v[0].pos[2] + v[2].pos[2]) * 0.5, f64::from(v[0].pos[1] + v[2].pos[1]) * 0.5) - mid;
            p.dot(DVec2::new(-f64::from(v[0].normal[2]), f64::from(v[0].normal[1])))
        }).sum();
        if out < 0.0 {
            for v in &mut m.vertices[..n * 4] {
                v.normal = v.normal.map(|c| -c);
            }
            for t in m.indices[..n * 6].chunks_mut(3) {
                t.swap(1, 2);
            }
        }
    }
    m
}

/// Rectangle with round corners, counter-clockwise.
#[must_use]
pub fn round_rect(lo: DVec2, hi: DVec2, r: f64) -> Vec<DVec2> {
    let r = r.min((hi - lo).min_element() * 0.499);
    let mut out = Vec::new();
    for (k, c) in [DVec2::new(hi.x - r, lo.y + r), hi - r, DVec2::new(lo.x + r, hi.y - r), lo + r].into_iter().enumerate() {
        for i in 0..=6 {
            let a = (k as f64 - 1.0 + f64::from(i) / 6.0) * std::f64::consts::FRAC_PI_2;
            out.push(c + DVec2::new(a.cos(), a.sin()) * r);
        }
    }
    out
}

/// Plate in the XY plane between `z0` and `z1` with holes. All loops counter-clockwise.
#[must_use]
pub fn pierced(outline: &[DVec2], holes: &[Vec<DVec2>], z0: f64, z1: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let mut loops = vec![outline.to_vec()];
    loops.extend(holes.iter().map(|h| h.iter().rev().copied().collect()));
    let tris = triangulate_region(&loops);
    for (z, s) in [(z0, -1.0), (z1, 1.0)] {
        let id: Vec<u32> = loops.iter().flatten().map(|p| vert(&mut m, p.extend(z), DVec3::Z * s, *p)).collect();
        for t in &tris {
            face(&mut m, t.map(|i| id[i as usize]));
        }
    }
    for l in &loops {
        let n = l.len();
        for i in 0..n {
            let (a, b) = (l[i], l[(i + 1) % n]);
            let q = -(b - a).perp().extend(0.0);
            let id = [(a, z0), (b, z0), (b, z1), (a, z1)].map(|(p, z)| vert(&mut m, p.extend(z), q, p));
            face(&mut m, [id[0], id[1], id[2]]);
            face(&mut m, [id[0], id[2], id[3]]);
        }
    }
    m
}

/// Smooth sheet over a grid of points.
#[must_use]
pub fn sheet(nu: usize, nv: usize, f: impl Fn(f64, f64) -> DVec3) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (du, dv) = (1.0 / nu as f64, 1.0 / nv as f64);
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (i as f64 * du, j as f64 * dv);
            let e = 1e-4;
            let n = (f((u + e).min(1.0), v) - f((u - e).max(0.0), v)).cross(f(u, (v + e).min(1.0)) - f(u, (v - e).max(0.0)));
            vert(&mut m, f(u, v), n, DVec2::new(u, v));
        }
    }
    let w = nu as u32 + 1;
    for j in 0..nv as u32 {
        for i in 0..nu as u32 {
            let a = j * w + i;
            face(&mut m, [a, a + 1, a + w + 1]);
            face(&mut m, [a, a + w + 1, a + w]);
        }
    }
    m
}

/// Repeatable chance: 0 to 1 from any two numbers.
#[must_use]
pub fn luck(a: u32, b: u32) -> f64 {
    let mut h = a.wrapping_mul(0x9e37_79b9) ^ b.wrapping_mul(0x85eb_ca6b).rotate_left(13);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    f64::from(h ^ (h >> 15)) / f64::from(u32::MAX)
}
